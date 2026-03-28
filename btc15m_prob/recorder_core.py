"""Coinbase websocket recorder that emits compact 1-second snapshot rows."""

from __future__ import annotations

import asyncio
import logging
import signal
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import orjson
import websockets

from .constants import DEFAULT_LARGE_TRADE_SIZE_BTC, DEFAULT_PRODUCT_ID, DEFAULT_WS_URL
from .orderbook import OrderBook
from .storage import JsonlGzipWriter, SnapshotBatchWriter
from .utils import parse_coinbase_timestamp, ts_to_epoch_s

LOGGER = logging.getLogger(__name__)
SnapshotHandler = Callable[[dict], None]
BOGUS_EVENT_TIME_CUTOFF_S = 946_684_800  # 2000-01-01 UTC


def _parse_exchange_second(value: str | None) -> int | None:
    parsed = None
    try:
        parsed = parse_coinbase_timestamp(value)
    except ValueError:
        parsed = None
    if parsed is not None:
        return ts_to_epoch_s(parsed)
    if not value:
        return None
    cleaned = value.split(" UTC", 1)[0].split(" m=+", 1)[0].strip()
    parts = cleaned.split()
    if len(parts) != 3:
        return None
    date_part, time_part, offset_part = parts
    fmt = "%Y-%m-%d %H:%M:%S %z"
    if "." in time_part:
        prefix, fractional = time_part.split(".", 1)
        time_part = f"{prefix}.{fractional[:6]}"
        fmt = "%Y-%m-%d %H:%M:%S.%f %z"
    try:
        parsed_dt = datetime.strptime(f"{date_part} {time_part} {offset_part}", fmt)
    except ValueError:
        return None
    return int(parsed_dt.timestamp())


def _is_bogus_event_second(second_ts: int | None) -> bool:
    return second_ts is None or second_ts < BOGUS_EVENT_TIME_CUTOFF_S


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

    def row_fields(self) -> dict[str, float | int | None]:
        return {
            "first_trade_px": self.first_trade_px,
            "last_trade_px": self.last_trade_px,
            "max_trade_px": self.max_trade_px,
            "min_trade_px": self.min_trade_px,
            "trade_count": self.trade_count,
            "trade_volume": self.trade_volume,
            "trade_notional": self.trade_notional,
            "aggressor_buy_volume": self.aggressor_buy_volume,
            "aggressor_sell_volume": self.aggressor_sell_volume,
            "aggressor_signed_volume": self.aggressor_signed_volume,
            "aggressor_buy_count": self.aggressor_buy_count,
            "aggressor_sell_count": self.aggressor_sell_count,
            "large_trade_count": self.large_trade_count,
        }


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

    def row_fields(self) -> dict[str, float | int]:
        return {
            "bid_update_count": self.bid_update_count,
            "ask_update_count": self.ask_update_count,
            "bid_add_size": self.bid_add_size,
            "bid_cancel_size": self.bid_cancel_size,
            "ask_add_size": self.ask_add_size,
            "ask_cancel_size": self.ask_cancel_size,
        }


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
    emit_lag_s: int = 2


class CoinbaseRecorder:
    def __init__(
        self,
        config: RecorderConfig,
        snapshot_handlers: Optional[list[SnapshotHandler]] = None,
    ) -> None:
        self.config = config
        self.snapshot_handlers = snapshot_handlers or []
        self.orderbook = OrderBook()

        self.stop_event = asyncio.Event()
        self.session_id = ""
        self.session_start_ts_s = 0
        self.reconnect_index = 0

        self.trade_buckets: dict[int, TradeSecondAccumulator] = {}
        self.book_flow_buckets: dict[int, BookFlowAccumulator] = {}
        self.book_snapshot_by_second: dict[int, dict] = {}
        self.heartbeat_counter_by_second: dict[int, int] = {}
        self.heartbeat_gap_seconds: set[int] = set()

        self.next_emit_second: int | None = None
        self.last_emitted_book_snapshot: dict | None = None
        self.last_emitted_trade_price: float | None = None
        self.last_emitted_trade_second: int | None = None
        self.last_emitted_heartbeat_counter: int | None = None
        self.last_emitted_heartbeat_second: int | None = None
        self.last_received_heartbeat_counter: int | None = None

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
        async with websockets.connect(
            self.config.ws_url,
            ping_interval=20,
            ping_timeout=20,
            max_size=8_388_608,
        ) as ws:
            await self._subscribe(ws)
            self.flush_task = asyncio.create_task(self._flush_loop(), name="snapshot_flush_loop")
            try:
                async for raw in ws:
                    if self.stop_event.is_set():
                        break
                    await self._handle_raw_message(raw)
            finally:
                self._emit_ready_rows(cutoff_second=int(time.time()) - self.config.emit_lag_s)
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

        self.trade_buckets.clear()
        self.book_flow_buckets.clear()
        self.book_snapshot_by_second.clear()
        self.heartbeat_counter_by_second.clear()
        self.heartbeat_gap_seconds.clear()

        self.next_emit_second = None
        self.last_emitted_book_snapshot = None
        self.last_emitted_trade_price = None
        self.last_emitted_trade_second = None
        self.last_emitted_heartbeat_counter = None
        self.last_emitted_heartbeat_second = None
        self.last_received_heartbeat_counter = None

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
        elif channel == "market_trades":
            self._handle_market_trades(payload)
        elif channel in {"level2", "l2_data"}:
            self._handle_level2(payload)

    def _second_already_emitted(self, second_ts: int) -> bool:
        return self.next_emit_second is not None and second_ts < self.next_emit_second

    def _ensure_emit_cursor(self, second_ts: int | None = None) -> None:
        if self.next_emit_second is not None:
            return
        candidates = list(self.trade_buckets.keys()) + list(self.book_snapshot_by_second.keys())
        if candidates:
            self.next_emit_second = min(candidates)

    def _trade_bucket(self, second_ts: int) -> TradeSecondAccumulator:
        bucket = self.trade_buckets.get(second_ts)
        if bucket is None:
            bucket = TradeSecondAccumulator()
            self.trade_buckets[second_ts] = bucket
        return bucket

    def _book_flow_bucket(self, second_ts: int) -> BookFlowAccumulator:
        bucket = self.book_flow_buckets.get(second_ts)
        if bucket is None:
            bucket = BookFlowAccumulator()
            self.book_flow_buckets[second_ts] = bucket
        return bucket

    def _store_book_snapshot(self, second_ts: int) -> None:
        if not self.orderbook.in_sync:
            return
        if self._second_already_emitted(second_ts):
            return
        self.book_snapshot_by_second[second_ts] = self.orderbook.snapshot_features()
        self._ensure_emit_cursor(second_ts)

    def _handle_heartbeats(self, payload: dict) -> None:
        payload_ts_s = _parse_exchange_second(payload.get("timestamp"))
        for event in payload.get("events", []):
            counter_raw = event.get("heartbeat_counter")
            if counter_raw is None:
                continue
            counter = int(counter_raw)
            heartbeat_ts_s = (
                _parse_exchange_second(event.get("current_time"))
                or payload_ts_s
                or int(time.time())
            )
            if self.last_received_heartbeat_counter is not None and counter > self.last_received_heartbeat_counter + 1:
                if not self._second_already_emitted(heartbeat_ts_s):
                    self.heartbeat_gap_seconds.add(heartbeat_ts_s)
            self.last_received_heartbeat_counter = counter
            if self._second_already_emitted(heartbeat_ts_s):
                continue
            existing = self.heartbeat_counter_by_second.get(heartbeat_ts_s)
            if existing is None or counter >= existing:
                self.heartbeat_counter_by_second[heartbeat_ts_s] = counter

    def _handle_market_trades(self, payload: dict) -> None:
        payload_ts_s = _parse_exchange_second(payload.get("timestamp"))
        for event in payload.get("events", []):
            for trade in event.get("trades", []):
                price = float(trade["price"])
                size = float(trade["size"])
                maker_side = str(trade.get("side", "BUY"))
                trade_ts = parse_coinbase_timestamp(trade.get("time"))
                trade_ts_s = ts_to_epoch_s(trade_ts) or payload_ts_s or int(time.time())
                if self._second_already_emitted(trade_ts_s):
                    LOGGER.debug("Dropping late trade for already emitted second %s", trade_ts_s)
                    continue
                bucket = self._trade_bucket(trade_ts_s)
                bucket.add_trade(price, size, maker_side, self.config.large_trade_size_btc)
                self._ensure_emit_cursor(trade_ts_s)

    def _handle_level2(self, payload: dict) -> None:
        payload_ts_s = _parse_exchange_second(payload.get("timestamp"))
        now_s = int(time.time())
        for event in payload.get("events", []):
            event_type = str(event.get("type", "update")).lower()
            updates = event.get("updates", [])
            if event_type == "snapshot":
                self.orderbook.apply_snapshot(updates)
                snapshot_second = None
                for update in updates:
                    candidate_second = _parse_exchange_second(update.get("event_time"))
                    if not _is_bogus_event_second(candidate_second):
                        snapshot_second = candidate_second
                        break
                if snapshot_second is None:
                    snapshot_second = now_s
                self._store_book_snapshot(snapshot_second)
                continue

            for update in updates:
                side = str(update["side"]).lower()
                price = float(update["price_level"])
                new_qty = float(update["new_quantity"])
                event_second = _parse_exchange_second(update.get("event_time"))
                if event_second is None:
                    event_second = payload_ts_s or now_s
                old_qty = self.orderbook.apply_update(side, price, new_qty)
                if self._second_already_emitted(event_second):
                    LOGGER.debug("Applied late level2 update for already emitted second %s", event_second)
                    continue
                self._book_flow_bucket(event_second).add_update(side, old_qty=old_qty, new_qty=new_qty)
                self._store_book_snapshot(event_second)

    async def _flush_loop(self) -> None:
        while not self.stop_event.is_set():
            await asyncio.sleep(0.25)
            cutoff_second = int(time.time()) - self.config.emit_lag_s
            self._emit_ready_rows(cutoff_second=cutoff_second)

    def _emit_ready_rows(self, *, cutoff_second: int) -> None:
        self._ensure_emit_cursor()
        while self.next_emit_second is not None and self.next_emit_second <= cutoff_second:
            second_ts = self.next_emit_second
            row = self._build_snapshot_row(second_ts)
            self._discard_second(second_ts)
            self.next_emit_second += 1
            if row is None:
                continue
            self.snapshot_writer.add_row(row)
            for handler in self.snapshot_handlers:
                handler(row)

    def _build_snapshot_row(self, second_ts: int) -> dict | None:
        current_book_snapshot = self.book_snapshot_by_second.get(second_ts)
        if current_book_snapshot is not None:
            book = dict(current_book_snapshot)
        elif self.last_emitted_book_snapshot is not None:
            book = dict(self.last_emitted_book_snapshot)
        else:
            return None

        trade_bucket = self.trade_buckets.get(second_ts)
        if trade_bucket is not None and trade_bucket.trade_count > 0:
            trade_fields = trade_bucket.row_fields()
            last_trade_price = trade_bucket.last_trade_px
            trade_second = second_ts
        else:
            trade_fields = TradeSecondAccumulator().row_fields()
            last_trade_price = self.last_emitted_trade_price
            trade_second = self.last_emitted_trade_second
        trade_lag = None if trade_second is None else max(second_ts - trade_second, 0)

        book_flow_bucket = self.book_flow_buckets.get(second_ts)
        book_flow_fields = (
            book_flow_bucket.row_fields() if book_flow_bucket is not None else BookFlowAccumulator().row_fields()
        )

        heartbeat_counter = self.heartbeat_counter_by_second.get(second_ts, self.last_emitted_heartbeat_counter)
        heartbeat_second = (
            second_ts if second_ts in self.heartbeat_counter_by_second else self.last_emitted_heartbeat_second
        )
        heartbeat_lag = None if heartbeat_second is None else max(second_ts - heartbeat_second, 0)
        heartbeat_gap = bool(second_ts in self.heartbeat_gap_seconds or ((heartbeat_lag or 0) > 2))

        row = {
            "session_id": self.session_id,
            "session_start_ts_s": self.session_start_ts_s,
            "reconnect_index": self.reconnect_index,
            "product_id": self.config.product_id,
            "second_ts": int(second_ts),
            "heartbeat_counter": heartbeat_counter,
            "heartbeat_gap": heartbeat_gap,
            "seconds_since_last_heartbeat": heartbeat_lag,
            "seconds_since_last_trade": trade_lag,
            "last_trade_price": last_trade_price,
        }
        row.update(trade_fields)
        row.update(book_flow_fields)
        row.update(book)

        if current_book_snapshot is not None:
            self.last_emitted_book_snapshot = dict(current_book_snapshot)
        if trade_bucket is not None and trade_bucket.trade_count > 0:
            self.last_emitted_trade_price = trade_bucket.last_trade_px
            self.last_emitted_trade_second = second_ts
        if second_ts in self.heartbeat_counter_by_second:
            self.last_emitted_heartbeat_counter = self.heartbeat_counter_by_second[second_ts]
            self.last_emitted_heartbeat_second = second_ts
        return row

    def _discard_second(self, second_ts: int) -> None:
        self.trade_buckets.pop(second_ts, None)
        self.book_flow_buckets.pop(second_ts, None)
        self.book_snapshot_by_second.pop(second_ts, None)
        self.heartbeat_counter_by_second.pop(second_ts, None)
        self.heartbeat_gap_seconds.discard(second_ts)

    def _close_writers(self) -> None:
        if self.snapshot_writer is not None:
            self.snapshot_writer.close()
            self.snapshot_writer = None
        if self.raw_writer is not None:
            self.raw_writer.close()
            self.raw_writer = None
