"""Coinbase websocket recorder that emits compact 1-second snapshot rows."""

from __future__ import annotations

import asyncio
import logging
import math
import signal
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

import orjson
import websockets

from .constants import DEFAULT_LARGE_TRADE_SIZE_BTC, DEFAULT_PRODUCT_ID, DEFAULT_WS_URL
from .orderbook import OrderBook
from .storage import JsonlGzipWriter, SnapshotBatchWriter
from .utils import parse_coinbase_timestamp, ts_to_epoch_s

LOGGER = logging.getLogger(__name__)
SnapshotHandler = Callable[[dict], None]


@dataclass
class TradeSecondAccumulator:
    first_trade_px: float | None = None
    last_trade_px: float | None = None
    max_trade_px: float | None = None
    min_trade_px: float | None = None
    trade_volume: float = 0.0
    trade_notional: float = 0.0
    aggressor_buy_volume: float = 0.0
    aggressor_sell_volume: float = 0.0
    aggressor_buy_count: int = 0
    aggressor_sell_count: int = 0
    trade_count: int = 0
    large_trade_count: int = 0

    def add_trade(self, price: float, size: float, maker_side: str, large_trade_size_btc: float) -> None:
        if self.first_trade_px is None:
            self.first_trade_px = price
        self.last_trade_px = price
        self.max_trade_px = price if self.max_trade_px is None else max(self.max_trade_px, price)
        self.min_trade_px = price if self.min_trade_px is None else min(self.min_trade_px, price)
        self.trade_volume += size
        self.trade_notional += price * size
        self.trade_count += 1
        if size >= large_trade_size_btc:
            self.large_trade_count += 1

        side = maker_side.upper()
        # Coinbase market_trades.side is the MAKER side. Aggressor is opposite.
        if side == "SELL":
            self.aggressor_buy_volume += size
            self.aggressor_buy_count += 1
        else:
            self.aggressor_sell_volume += size
            self.aggressor_sell_count += 1

    @property
    def aggressor_signed_volume(self) -> float:
        return self.aggressor_buy_volume - self.aggressor_sell_volume

    def reset(self) -> None:
        self.__dict__.update(type(self)().__dict__)


@dataclass
class BookFlowAccumulator:
    bid_update_count: int = 0
    ask_update_count: int = 0
    bid_add_size: float = 0.0
    bid_cancel_size: float = 0.0
    ask_add_size: float = 0.0
    ask_cancel_size: float = 0.0

    def add_update(self, side: str, old_qty: float, new_qty: float) -> None:
        diff = new_qty - old_qty
        if side == "bid":
            self.bid_update_count += 1
            if diff >= 0.0:
                self.bid_add_size += diff
            else:
                self.bid_cancel_size += abs(diff)
        else:
            self.ask_update_count += 1
            if diff >= 0.0:
                self.ask_add_size += diff
            else:
                self.ask_cancel_size += abs(diff)

    def reset(self) -> None:
        self.__dict__.update(type(self)().__dict__)


@dataclass
class RecorderConfig:
    output_dir: Path
    product_id: str = DEFAULT_PRODUCT_ID
    ws_url: str = DEFAULT_WS_URL
    file_format: str = "auto"
    batch_size: int = 1_000
    raw_dir: Path | None = None
    large_trade_size_btc: float = DEFAULT_LARGE_TRADE_SIZE_BTC
    log_level: str = "INFO"


class CoinbaseRecorder:
    def __init__(
        self,
        config: RecorderConfig,
        snapshot_handlers: Optional[list[SnapshotHandler]] = None,
    ) -> None:
        self.config = config
        self.snapshot_handlers = snapshot_handlers or []
        self.orderbook = OrderBook()
        self.trade_acc = TradeSecondAccumulator()
        self.book_flow_acc = BookFlowAccumulator()

        self.stop_event = asyncio.Event()
        self.session_id = ""
        self.session_start_ts_s = 0
        self.reconnect_index = 0
        self.last_trade_price: float | None = None
        self.last_trade_ts_s: int | None = None
        self.heartbeat_counter: int | None = None
        self.last_heartbeat_ts_s: int | None = None
        self.heartbeat_gap_pending = False

        self.snapshot_writer: SnapshotBatchWriter | None = None
        self.raw_writer: JsonlGzipWriter | None = None
        self.flush_task: asyncio.Task | None = None

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop_event.set)
            except NotImplementedError:  # pragma: no cover - Windows fallback
                signal.signal(sig, lambda *_: self.stop_event.set())

        backoff_s = 1.0
        while not self.stop_event.is_set():
            try:
                await self._run_single_connection()
                backoff_s = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - runtime/network dependent
                LOGGER.exception("Recorder connection failed: %s", exc)
                await asyncio.sleep(backoff_s)
                backoff_s = min(backoff_s * 2.0, 30.0)
                self.reconnect_index += 1

        self._close_writers()

    async def _run_single_connection(self) -> None:
        self._new_session()
        LOGGER.info("Connecting to %s for %s", self.config.ws_url, self.config.product_id)
        async with websockets.connect(self.config.ws_url, ping_interval=20, ping_timeout=20, max_size=8_388_608) as ws:
            await self._subscribe(ws)
            self.flush_task = asyncio.create_task(self._flush_loop(), name="snapshot_flush_loop")
            try:
                async for raw in ws:
                    if self.stop_event.is_set():
                        break
                    await self._handle_raw_message(raw)
            finally:
                if self.flush_task:
                    self.flush_task.cancel()
                    try:
                        await self.flush_task
                    except asyncio.CancelledError:
                        pass
                self._close_writers()

    def _new_session(self) -> None:
        self.session_id = uuid.uuid4().hex[:16]
        self.session_start_ts_s = int(time.time())
        self.orderbook.reset()
        self.trade_acc.reset()
        self.book_flow_acc.reset()
        self.last_trade_price = None
        self.last_trade_ts_s = None
        self.heartbeat_counter = None
        self.last_heartbeat_ts_s = None
        self.heartbeat_gap_pending = False
        self.snapshot_writer = SnapshotBatchWriter(
            output_dir=self.config.output_dir,
            prefix="snapshots",
            session_id=self.session_id,
            file_format=self.config.file_format,
            batch_size=self.config.batch_size,
        )
        if self.config.raw_dir is not None:
            raw_path = self.config.raw_dir / f"raw_{self.session_id}.jsonl.gz"
            self.raw_writer = JsonlGzipWriter(raw_path)
        else:
            self.raw_writer = None
        LOGGER.info("Started new recorder session %s", self.session_id)

    async def _subscribe(self, ws: websockets.WebSocketClientProtocol) -> None:
        product_ids = [self.config.product_id]
        requests = [
            {"type": "subscribe", "channel": "level2", "product_ids": product_ids},
            {"type": "subscribe", "channel": "market_trades", "product_ids": product_ids},
            {"type": "subscribe", "channel": "heartbeats"},
        ]
        for request in requests:
            await ws.send(orjson.dumps(request).decode("utf-8"))

    async def _handle_raw_message(self, raw: str | bytes) -> None:
        payload = orjson.loads(raw)
        if self.raw_writer is not None:
            self.raw_writer.write_line(raw.decode("utf-8") if isinstance(raw, bytes) else raw)

        channel = str(payload.get("channel", "")).lower()
        if channel == "heartbeats":
            self._handle_heartbeats(payload)
        elif channel in {"market_trades"}:
            self._handle_market_trades(payload)
        elif channel in {"level2", "l2_data"}:
            self._handle_level2(payload)
        else:
            return

    def _handle_heartbeats(self, payload: dict) -> None:
        now_s = int(time.time())
        for event in payload.get("events", []):
            counter_raw = event.get("heartbeat_counter")
            if counter_raw is None:
                continue
            counter = int(counter_raw)
            if self.heartbeat_counter is not None and counter > self.heartbeat_counter + 1:
                self.heartbeat_gap_pending = True
            self.heartbeat_counter = counter
            self.last_heartbeat_ts_s = now_s

    def _handle_market_trades(self, payload: dict) -> None:
        for event in payload.get("events", []):
            trades = event.get("trades", [])
            for trade in trades:
                price = float(trade["price"])
                size = float(trade["size"])
                maker_side = str(trade.get("side", "BUY"))
                trade_ts = parse_coinbase_timestamp(trade.get("time"))
                trade_ts_s = ts_to_epoch_s(trade_ts)
                self.last_trade_price = price
                if trade_ts_s is not None:
                    self.last_trade_ts_s = trade_ts_s
                self.trade_acc.add_trade(price, size, maker_side, self.config.large_trade_size_btc)

    def _handle_level2(self, payload: dict) -> None:
        for event in payload.get("events", []):
            event_type = str(event.get("type", "update")).lower()
            updates = event.get("updates", [])
            if event_type == "snapshot":
                self.orderbook.apply_snapshot(updates)
                continue
            for update in updates:
                side = str(update["side"]).lower()
                price = float(update["price_level"])
                new_qty = float(update["new_quantity"])
                old_qty = self.orderbook.apply_update(side, price, new_qty)
                self.book_flow_acc.add_update(side, old_qty=old_qty, new_qty=new_qty)

    async def _flush_loop(self) -> None:
        while not self.stop_event.is_set():
            next_boundary = math.floor(time.time()) + 1
            sleep_s = max(next_boundary - time.time(), 0.0)
            await asyncio.sleep(sleep_s)
            second_ts = next_boundary - 1
            row = self._build_snapshot_row(second_ts)
            if row is None:
                continue
            self.snapshot_writer.add_row(row)
            for handler in self.snapshot_handlers:
                handler(row)
            self.trade_acc.reset()
            self.book_flow_acc.reset()
            self.heartbeat_gap_pending = False

    def _build_snapshot_row(self, second_ts: int) -> dict | None:
        if not self.orderbook.in_sync and self.last_trade_price is None:
            return None

        book = self.orderbook.snapshot_features()
        heartbeat_lag = None
        if self.last_heartbeat_ts_s is not None:
            heartbeat_lag = max(second_ts - self.last_heartbeat_ts_s, 0)
        trade_lag = None
        if self.last_trade_ts_s is not None:
            trade_lag = max(second_ts - self.last_trade_ts_s, 0)

        row = {
            "session_id": self.session_id,
            "session_start_ts_s": self.session_start_ts_s,
            "reconnect_index": self.reconnect_index,
            "product_id": self.config.product_id,
            "second_ts": int(second_ts),
            "heartbeat_counter": self.heartbeat_counter,
            "heartbeat_gap": bool(self.heartbeat_gap_pending or ((heartbeat_lag or 0) > 2)),
            "seconds_since_last_heartbeat": heartbeat_lag,
            "seconds_since_last_trade": trade_lag,
            "last_trade_price": self.last_trade_price,
            "first_trade_px": self.trade_acc.first_trade_px,
            "last_trade_px": self.trade_acc.last_trade_px,
            "max_trade_px": self.trade_acc.max_trade_px,
            "min_trade_px": self.trade_acc.min_trade_px,
            "trade_count": self.trade_acc.trade_count,
            "trade_volume": self.trade_acc.trade_volume,
            "trade_notional": self.trade_acc.trade_notional,
            "aggressor_buy_volume": self.trade_acc.aggressor_buy_volume,
            "aggressor_sell_volume": self.trade_acc.aggressor_sell_volume,
            "aggressor_signed_volume": self.trade_acc.aggressor_signed_volume,
            "aggressor_buy_count": self.trade_acc.aggressor_buy_count,
            "aggressor_sell_count": self.trade_acc.aggressor_sell_count,
            "large_trade_count": self.trade_acc.large_trade_count,
            "bid_update_count": self.book_flow_acc.bid_update_count,
            "ask_update_count": self.book_flow_acc.ask_update_count,
            "bid_add_size": self.book_flow_acc.bid_add_size,
            "bid_cancel_size": self.book_flow_acc.bid_cancel_size,
            "ask_add_size": self.book_flow_acc.ask_add_size,
            "ask_cancel_size": self.book_flow_acc.ask_cancel_size,
        }
        row.update(book)
        return row

    def _close_writers(self) -> None:
        if self.snapshot_writer is not None:
            self.snapshot_writer.close()
            self.snapshot_writer = None
        if self.raw_writer is not None:
            self.raw_writer.close()
            self.raw_writer = None
