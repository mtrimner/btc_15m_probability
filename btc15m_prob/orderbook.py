"""Minimal in-memory order book for Coinbase Advanced Trade level2 messages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

from .constants import DEPTH_LEVELS
from .utils import safe_div


@dataclass
class OrderBook:
    bids: Dict[float, float] = field(default_factory=dict)
    asks: Dict[float, float] = field(default_factory=dict)
    in_sync: bool = False

    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.in_sync = False

    def apply_snapshot(self, updates: Iterable[dict]) -> None:
        self.reset()
        for update in updates:
            side = str(update["side"]).lower()
            price = float(update["price_level"])
            qty = float(update["new_quantity"])
            if qty <= 0.0:
                continue
            if side == "bid":
                self.bids[price] = qty
            else:
                self.asks[price] = qty
        self.in_sync = True

    def apply_update(self, side: str, price: float, qty: float) -> float:
        book = self.bids if side == "bid" else self.asks
        old_qty = float(book.get(price, 0.0))
        if qty <= 0.0:
            book.pop(price, None)
        else:
            book[price] = qty
        return old_qty

    def _top_prices(self, side: str, depth: int = DEPTH_LEVELS) -> List[Tuple[float, float]]:
        book = self.bids if side == "bid" else self.asks
        if not book:
            return []
        reverse = side == "bid"
        prices = sorted(book.keys(), reverse=reverse)[:depth]
        return [(price, float(book[price])) for price in prices]

    def best_bid(self) -> Tuple[float | None, float | None]:
        levels = self._top_prices("bid", depth=1)
        return levels[0] if levels else (None, None)

    def best_ask(self) -> Tuple[float | None, float | None]:
        levels = self._top_prices("ask", depth=1)
        return levels[0] if levels else (None, None)

    def snapshot_features(self, depth_levels: int = DEPTH_LEVELS) -> dict:
        bid_levels = self._top_prices("bid", depth_levels)
        ask_levels = self._top_prices("ask", depth_levels)
        result: dict[str, float | int | bool | None] = {"book_in_sync": self.in_sync}

        best_bid_px, best_bid_sz = bid_levels[0] if bid_levels else (None, None)
        best_ask_px, best_ask_sz = ask_levels[0] if ask_levels else (None, None)
        result.update(
            {
                "best_bid_px": best_bid_px,
                "best_bid_sz": best_bid_sz,
                "best_ask_px": best_ask_px,
                "best_ask_sz": best_ask_sz,
            }
        )

        if best_bid_px is not None and best_ask_px is not None:
            mid_price = 0.5 * (best_bid_px + best_ask_px)
            spread = best_ask_px - best_bid_px
            microprice = (
                (best_ask_px * float(best_bid_sz)) + (best_bid_px * float(best_ask_sz))
            ) / max(float(best_bid_sz) + float(best_ask_sz), 1e-12)
        else:
            mid_price = None
            spread = None
            microprice = None
        result.update({"mid_price": mid_price, "spread": spread, "microprice_l1": microprice})

        bid_depth_1 = sum(size for _, size in bid_levels[:1])
        ask_depth_1 = sum(size for _, size in ask_levels[:1])
        bid_depth_3 = sum(size for _, size in bid_levels[:3])
        ask_depth_3 = sum(size for _, size in ask_levels[:3])
        bid_depth_5 = sum(size for _, size in bid_levels[:5])
        ask_depth_5 = sum(size for _, size in ask_levels[:5])
        result.update(
            {
                "bid_depth_1": bid_depth_1,
                "ask_depth_1": ask_depth_1,
                "bid_depth_3": bid_depth_3,
                "ask_depth_3": ask_depth_3,
                "bid_depth_5": bid_depth_5,
                "ask_depth_5": ask_depth_5,
            }
        )

        cross_weighted_notional = 0.0
        total_depth = 0.0
        for (bid_px, bid_sz), (ask_px, ask_sz) in zip(bid_levels, ask_levels):
            cross_weighted_notional += ask_px * bid_sz + bid_px * ask_sz
            total_depth += bid_sz + ask_sz
        result["vamp_5"] = safe_div(cross_weighted_notional, total_depth, default=mid_price or 0.0)

        for idx in range(depth_levels):
            level = idx + 1
            bid_px, bid_sz = bid_levels[idx] if idx < len(bid_levels) else (None, None)
            ask_px, ask_sz = ask_levels[idx] if idx < len(ask_levels) else (None, None)
            result[f"bid_px_{level}"] = bid_px
            result[f"bid_sz_{level}"] = bid_sz
            result[f"ask_px_{level}"] = ask_px
            result[f"ask_sz_{level}"] = ask_sz
        return result
