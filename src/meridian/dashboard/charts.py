"""Altair chart builders for the dashboard.

Colour rules (validated categorical palette, light and dark steps):

* colour follows the entity, never its rank: each asset / strategy / benchmark has a fixed
  slot, so filtering never repaints the survivors;
* a variant run ("<strategy>@<variant>", or the older "<strategy>_no_breaker") shares its
  strategy's hue and is drawn dashed (composite encoding instead of a new hue);
* signed values (returns, drawdowns) use the blue <-> red diverging pair;
* one y-axis per chart; equity curves share a log axis (same starting capital);
* hover tooltips everywhere; every chart has a table twin in the app.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

PALETTE = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
              "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef",
             "#eb6263"],
}
NEUTRAL = {"light": "#9c9c9c", "dark": "#666666"}      # cash / non-entity marks
POSITIVE = {"light": "#257de0", "dark": "#338ced"}     # diverging poles
NEGATIVE = {"light": "#ec4647", "dark": "#eb6263"}
RULE = {"light": "#c2c2c2", "dark": "#474747"}

ASSET_SLOTS = {"BTC": 0, "ETH": 1, "SOL": 2, "BNB": 3, "XRP": 4}
RUN_SLOTS = {"equal_weight": 0, "momentum": 1, "volatility_adjusted": 2, "btc_hold": 3,
             "equal_weight_hold": 4, "market_index": 5}
NO_BREAKER = "_no_breaker"          # variant suffix used by runs saved before variants
VARIANT_SEP = "@"


def base_name(name: str) -> str:
    return name.split(VARIANT_SEP, 1)[0].removesuffix(NO_BREAKER)


def is_variant(name: str) -> bool:
    return base_name(name) != name


def _mode(mode: str | None) -> str:
    return "dark" if mode == "dark" else "light"


def entity_color(name: str, mode: str | None = None) -> str:
    m = _mode(mode)
    if name == "Cash":
        return NEUTRAL[m]
    base = base_name(name)
    slot = ASSET_SLOTS.get(base, RUN_SLOTS.get(base))
    if slot is None:                       # unknown entity: neutral, never a new hue
        return NEUTRAL[m]
    return PALETTE[m][slot]


def _color_scale(names: list[str], mode: str | None) -> alt.Scale:
    return alt.Scale(domain=names, range=[entity_color(n, mode) for n in names])


def line_chart(wide: pd.DataFrame, *, y_title: str, mode: str | None = None,
               log: bool = False, value_format: str = ",.0f", height: int = 320
               ) -> alt.Chart:
    """Multi-series line chart from a wide frame (index = time, one column per entity),
    with a legend, dashed variant runs and a nearest-point hover layer."""
    names = list(wide.columns)
    long = (wide.rename_axis("time").reset_index()
            .melt("time", var_name="series", value_name="value").dropna())
    dashes = [[6, 3] if is_variant(n) else [1, 0] for n in names]
    legend = (alt.Legend(title=None, orient="top", columns=4, symbolType="stroke",
                         symbolStrokeWidth=2) if len(names) > 1 else None)
    if log:
        lo, hi = float(long["value"].min()), float(long["value"].max())
        y_scale = alt.Scale(type="log", nice=False, domain=[lo * 0.9, hi * 1.1])
    else:
        y_scale = alt.Scale(zero=False)
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["time"],
                                  empty=False)
    base = alt.Chart(long).encode(
        x=alt.X("time:T", title=None),
        y=alt.Y("value:Q", title=y_title, scale=y_scale,
                axis=alt.Axis(tickCount=6, format=value_format if not log else "~s")),
        color=alt.Color("series:N", scale=_color_scale(names, mode), legend=legend),
    )
    # Dash encoded on the same field as colour, so the legend merges and shows it.
    lines = base.mark_line(strokeWidth=2).encode(
        strokeDash=alt.StrokeDash("series:N", legend=legend,
                                  scale=alt.Scale(domain=names, range=dashes)))
    hover = base.mark_point(size=60, filled=True).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("series:N", title="series"),
                 alt.Tooltip("time:T", title="time", format="%Y-%m-%d %H:%M"),
                 alt.Tooltip("value:Q", title=y_title, format=value_format)],
    ).add_params(nearest)
    rule = alt.Chart(long).mark_rule(color=RULE[_mode(mode)]).encode(
        x="time:T").transform_filter(nearest)
    return (lines + hover + rule).properties(height=height)


def drawdown_chart(drawdown: pd.Series, *, mode: str | None = None, height: int = 180
                   ) -> alt.Chart:
    df = drawdown.rename("drawdown").rename_axis("time").reset_index()
    color = NEGATIVE[_mode(mode)]
    area = alt.Chart(df).mark_area(color=color, opacity=0.25, line={"color": color,
                                                                   "strokeWidth": 2})
    return area.encode(
        x=alt.X("time:T", title=None),
        y=alt.Y("drawdown:Q", title="Drawdown", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("time:T", format="%Y-%m-%d %H:%M"),
                 alt.Tooltip("drawdown:Q", format=".1%")],
    ).properties(height=height)


def returns_bar_chart(returns: pd.Series, *, mode: str | None = None, height: int = 180
                      ) -> alt.Chart:
    """Daily returns as thin bars, blue up / red down (diverging pair)."""
    m = _mode(mode)
    df = returns.rename("return").rename_axis("day").reset_index()
    df["direction"] = df["return"].map(lambda r: "up" if r >= 0 else "down")
    return alt.Chart(df).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("day:T", title=None),
        y=alt.Y("return:Q", title="Daily return", axis=alt.Axis(format="%")),
        color=alt.Color("direction:N", legend=None, scale=alt.Scale(
            domain=["up", "down"], range=[POSITIVE[m], NEGATIVE[m]])),
        tooltip=[alt.Tooltip("day:T", format="%Y-%m-%d"),
                 alt.Tooltip("return:Q", format="+.2%")],
    ).properties(height=height)


def allocation_chart(weights: pd.Series, *, mode: str | None = None) -> alt.Chart:
    """Ranked horizontal bars (part-to-whole, <= 6 items), value labelled at the bar end."""
    df = weights.rename("weight").rename_axis("holding").reset_index()
    df = df.sort_values("weight", ascending=False)
    order = list(df["holding"])
    base = alt.Chart(df).encode(
        y=alt.Y("holding:N", sort=order, title=None),
        x=alt.X("weight:Q", title="Share of equity", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, max(0.35, float(df["weight"].max()) * 1.15)])),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color("holding:N", legend=None, scale=_color_scale(order, mode)),
        tooltip=[alt.Tooltip("holding:N"), alt.Tooltip("weight:Q", format=".1%")])
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("weight:Q",
                                                                     format=".1%"))
    return (bars + labels).properties(height=34 * len(df) + 20)


def price_chart(prices: pd.DataFrame, asset: str, *, mode: str | None = None,
                height: int = 320) -> alt.Chart:
    """Recent 1m closes for one asset."""
    wide = prices.set_index("timestamp")[["close"]].rename(columns={"close": asset})
    return line_chart(wide, y_title=f"{asset} price (USDT)", mode=mode,
                      value_format=",.4f", height=height)
