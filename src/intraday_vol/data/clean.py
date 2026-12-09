import exchange_calendars as xcals
import numpy as np
import pandas as pd


def _session_grid(index, cfg, calendar):
    if index.empty:
        raise ValueError("No dated trade bars")
    start, end = index.min().date(), index.max().date()
    schedule = calendar.schedule.loc[str(start) : str(end)]
    parts = []
    zone = cfg["timezone"]
    for day, session in schedule.iterrows():
        date = day.strftime("%Y-%m-%d")
        first = max(
            session["open"].tz_convert(zone), pd.Timestamp(f"{date} {cfg['session_open']}", tz=zone)
        )
        last = min(
            session["close"].tz_convert(zone),
            pd.Timestamp(f"{date} {cfg['session_close']}", tz=zone),
        )
        if first < last:
            parts.append(pd.date_range(first, last, inclusive="left", freq="min"))
    if not parts:
        raise ValueError(f"No regular sessions between {start} and {end}")
    return parts[0].append(parts[1:]).rename("timestamp")


def _last_observation(price, reset, days):
    """Day boundaries and unusable observations invalidate the previous price."""
    groups = [days, reset.cumsum()]
    last = price.groupby(groups, sort=False).ffill()
    stamp = price.index.to_series()
    last_time = stamp.where(price.notna()).groupby(groups, sort=False).ffill()
    age = (stamp - last_time).dt.total_seconds().div(60)
    return last, age.astype("Int32")


def clean_bars(asset, blocks, data_config, calendar=None):
    if calendar is None:
        calendar = xcals.get_calendar(data_config.get("calendar", "XNYS"))
    trade = blocks["trade"]
    grid = _session_grid(trade.index, data_config, calendar)
    bars = pd.DataFrame(index=grid)
    days = grid.normalize()
    q = {"asset": asset}
    off_session = trade.loc[~trade.index.isin(grid)]
    at_1600 = off_session.between_time("16:00", "16:00")
    for key, part in [("outside_session", off_session), ("outside_at_1600", at_1600)]:
        q[f"dropped_{key}_minutes"] = len(part)
        q[f"dropped_{key}_volume"] = part["trade_volume"].sum(min_count=1) if len(part) else 0
    for name, block in blocks.items():
        bars[f"has_{name}"] = grid.isin(block.index)
        part = block.reindex(grid).copy()
        close = part[f"{name}_close"]
        if name in ("bid", "ask"):
            part[f"{name}_close_raw"] = close.copy()
        ohlc = [f"{name}_{k}" for k in ("open", "high", "low", "close")]
        high, low = part[f"{name}_high"], part[f"{name}_low"]
        ends = part[[f"{name}_open", f"{name}_close"]]
        bad = (
            part[ohlc].le(0).any(axis=1)
            | high.lt(ends.max(axis=1))
            | low.gt(ends.min(axis=1))
            | high.lt(low)
        )
        part[f"{name}_bad_ohlc"] = bad
        part.loc[bad, ohlc] = np.nan
        activity = [f"{name}_{k}" for k in ("value", "volume", "ticks")]
        negative = part[activity].lt(0)
        q[f"{name}_bad_activity_rows"] = int(negative.any(axis=1).sum())
        q[f"{name}_bad_ohlc_rows"] = int(bad.sum())
        part[activity] = part[activity].mask(negative)
        bars = bars.join(part)
    if not bars["has_trade"].any():
        raise ValueError(f"{asset}: no regular-session trade bars")
    blocked = pd.Series(False, index=grid)
    for interval in data_config.get("excluded_intervals", {}).get(asset, []):
        start, end = (pd.Timestamp(x, tz=data_config["timezone"]) for x in interval)
        if start >= end:
            raise ValueError(f"{asset}: reversed exclusion interval")
        blocked |= (grid >= start) & (grid < end)
    bars["excluded_interval"] = blocked
    raw_cross = bars["bid_close_raw"].gt(bars["ask_close_raw"])
    bars["crossed_quote"] = raw_cross
    quote_limit = int(data_config.get("quote_fill_minutes", 3))
    # Legacy configs can still specify a finite limit; null uses same-session previous trade.
    trade_limit = data_config.get("trade_fill_minutes", 3)
    if trade_limit is not None and (type(trade_limit) is not int or trade_limit < 0):
        raise ValueError("trade_fill_minutes must be null or a nonnegative integer")
    if quote_limit < 0:
        raise ValueError("Fill limits must be nonnegative")
    observed_pair = bars.bid_close.notna() & bars.ask_close.notna() & ~raw_cross & ~blocked
    for side in ("bid", "ask"):
        col = f"{side}_close"
        valid = bars[col].mask(raw_cross | blocked)
        reset = (bars[f"has_{side}"] & valid.isna()) | blocked
        last, age = _last_observation(valid, reset, days)
        bars[f"{side}_age_min"] = age
        bars[col] = last.where(age.le(quote_limit))
    effective_cross = bars.bid_close.gt(bars.ask_close)
    bars["crossed_after_carry"] = effective_cross
    bars.loc[effective_cross | raw_cross, ["bid_close", "ask_close"]] = np.nan
    # Raw trade OHLC stays observed-only. price_for_limited_rv explicitly marks the proxy.
    real_price = bars.trade_close.mask(blocked)
    last, age = _last_observation(real_price, blocked | (bars.has_trade & real_price.isna()), days)
    eligible = ~bars.has_trade & observed_pair & last.notna()
    if trade_limit is not None:
        eligible &= age.le(trade_limit).fillna(False)
    bars["trade_age_min"] = age
    bars["trade_price_carried"] = eligible
    bars["price_for_limited_rv"] = real_price.fillna(last.where(eligible))
    bars.insert(0, "asset", asset)
    q.update(
        first_date=days.min().date(),
        last_date=days.max().date(),
        scheduled_minutes=len(bars),
        trade_minutes=int(bars.has_trade.sum()),
        missing_scheduled_minutes=int((~bars.has_trade).sum()),
        missing_bid_close=int((bars.has_trade & bars.bid_close_raw.isna()).sum()),
        missing_ask_close=int((bars.has_trade & bars.ask_close_raw.isna()).sum()),
        crossed_quotes=int((raw_cross & bars.has_trade).sum()),
        all_raw_crossed=int(raw_cross.sum()),
        crossed_after_carry=int(effective_cross.sum()),
        carried_trade_minutes=int(eligible.sum()),
    )
    return bars.reset_index(), q
