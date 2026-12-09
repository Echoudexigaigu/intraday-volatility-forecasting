"""Section 4.4 (calendar part): minutes since the open, day of week, time of day.

"Flexible time-of-day variables" are indicator (dummy) variables for each
half-hour block of the session (09:30-09:59, 10:00-10:29, ..., 15:30-15:59).
Unlike a single linear trend they can represent the U-shaped intraday pattern
of volatility. Day of week is encoded with one indicator per weekday.
"""

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri"]


def calendar_features(bars, panel, cfg):
    minute = panel.col
    out = {"minutes_since_open": minute.astype(float)}
    weekday = bars["timestamp"].dt.day_of_week.to_numpy()
    for i, name in enumerate(WEEKDAYS):
        out[f"dow_{name}"] = (weekday == i).astype(float)
    block = cfg["tod_block_minutes"]
    open_h, open_m = (int(x) for x in cfg["session_open"].split(":"))
    for start in range(0, 390, block):
        h, m = divmod(open_h * 60 + open_m + start, 60)
        out[f"tod_{h:02d}{m:02d}"] = ((minute >= start) & (minute < start + block)).astype(float)
    return out
