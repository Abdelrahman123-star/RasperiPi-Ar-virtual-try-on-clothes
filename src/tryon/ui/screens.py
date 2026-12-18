"""What each screen of the mirror contains, laid out for the window it is shown in.

Pure layout: no drawing, no camera, no files. A wide window gets its panel on the right, a tall one
(the TV on its side) gets it at the bottom.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tryon.ui.debug import Check, headline

PER_PAGE = 4


@dataclass(frozen=True)
class Item:
    """One thing to pick: a garment, or a saved outfit."""

    key: str
    name: str
    images: tuple[str, ...] = ()  # thumbnail files
    worn: bool = False


@dataclass(frozen=True)
class Widget:
    kind: str  # panel, button, card, text, bar, image
    rect: tuple[int, int, int, int]  # x, y, width, height in pixels
    text: str = ""
    action: str = ""  # non-empty: can be pressed
    style: str = ""  # button: "" or "accent"; text: "title", "body", "muted"
    images: tuple[str, ...] = ()
    value: float = 0.0  # bar: 0..1; row: 1 = selected
    detail: str = ""  # row: second line


@dataclass(frozen=True)
class Model:
    """Everything the screens can show."""

    screen: str = "welcome"
    message: tuple[str, str] = ("", "")
    progress: float = 0.0
    step: int = 1
    tabs: tuple[str, ...] = ("Tops", "Pants")
    tab: str = "Tops"
    items: tuple[Item, ...] = ()
    page: int = 0
    wearing: tuple[tuple[str, Item | None], ...] = ()  # (slot name, garment)
    editing: bool = False
    info: tuple[tuple[str, str], ...] = ()
    options: tuple[tuple[str, str, str], ...] = ()  # (action, label, value)
    toast: str = ""
    extra: tuple[str, ...] = field(default=())
    checks: tuple[Check, ...] = ()
    debug_sel: str = ""


def pages_for(count: int) -> int:
    return max((count + PER_PAGE - 1) // PER_PAGE, 1)


def build(m: Model, w: int, h: int) -> list[Widget]:
    u = min(w / 1280, h / 800) if w >= h else min(w / 800, h / 1280)

    def s(v: float) -> int:
        return round(v * u)

    out: list[Widget] = []
    tall = h > w
    pad = s(24)

    def message_card(title: str, detail: str, bar: float | None = None, label: str = "") -> None:
        cw, ch = min(s(620), w - 2 * pad), s(190 if bar is not None else 160)
        x, y = (w - cw) // 2, h - ch - s(40)
        out.append(Widget("panel", (x, y, cw, ch)))
        if label:
            out.append(Widget("text", (x, y + s(18), cw, s(26)), label, style="muted"))
        out.append(Widget("text", (x + pad, y + s(48), cw - 2 * pad, s(46)), title, style="title"))
        out.append(Widget("text", (x + pad, y + s(102), cw - 2 * pad, s(32)), detail, style="body"))
        if bar is not None:
            out.append(Widget("bar", (x + pad, y + ch - s(34), cw - 2 * pad, s(12)), value=bar))

    def button(rect: tuple[int, int, int, int], text: str, action: str, style: str = "") -> None:
        out.append(Widget("button", rect, text, action, style))

    def panel() -> tuple[int, int, int, int]:
        if tall:
            ph = round(h * 0.48)
            rect = (0, h - ph, w, ph)
        else:
            pw = round(min(w * 0.42, s(520)))
            rect = (w - pw, 0, pw, h)
        out.append(Widget("panel", rect))
        return rect

    def header(rect: tuple[int, int, int, int], title: str) -> int:
        x, y, pw, _ = rect
        out.append(Widget("text", (x + pad, y + pad, pw - 2 * pad - s(80), s(58)), title, style="title"))
        button((x + pw - pad - s(66), y + pad, s(66), s(58)), "X", "close")
        return y + pad + s(58) + s(16)

    def grid(rect: tuple[int, int, int, int], top: int, empty: str) -> None:
        x, y, pw, ph = rect
        nav_h = s(62)
        bottom = y + ph - pad - nav_h - s(14)
        if not m.items:
            out.append(Widget("text", (x + pad, top + s(60), pw - 2 * pad, s(40)), empty, style="body"))
            return
        gap = s(14)
        cw, ch = (pw - 2 * pad - gap) // 2, (bottom - top - gap) // 2
        pages = pages_for(len(m.items))
        page = m.page % pages
        for i, it in enumerate(m.items[page * PER_PAGE : (page + 1) * PER_PAGE]):
            rx, ry = x + pad + (i % 2) * (cw + gap), top + (i // 2) * (ch + gap)
            label = f"Remove {it.name}" if m.editing else it.name
            out.append(
                Widget(
                    "card",
                    (rx, ry, cw, ch),
                    label,
                    f"item:{it.key}",
                    "accent" if it.worn else "",
                    images=it.images,
                )
            )
        ny = y + ph - pad - nav_h
        if pages > 1:
            bw = s(140)
            button((x + pad, ny, bw, nav_h), "Back", "prev")
            button((x + pw - pad - bw, ny, bw, nav_h), "Next", "next")
            out.append(
                Widget(
                    "text",
                    (x + pad + bw, ny + nav_h // 3, pw - 2 * pad - 2 * bw, nav_h // 3),
                    f"{page + 1} of {pages}",
                    style="muted",
                )
            )

    def settings_button() -> None:
        button((pad, pad, s(150), s(58)), "Settings", "open:settings")

    screen = m.screen
    if screen == "welcome":
        out.append(Widget("text", (0, round(h * 0.14), w, s(110)), "HALO", style="brand"))
        out.append(Widget("text", (0, round(h * 0.14) + s(120), w, s(40)), "Your mirror", style="muted"))
        message_card("Stand in front of the mirror", "I will take care of the rest")
        settings_button()
    elif screen == "position":
        message_card(m.message[0] or "Stand in the outline", m.message[1], label="Step 1 of 2")
        settings_button()
    elif screen == "measure":
        message_card(m.message[0] or "Hold still", m.message[1], bar=m.progress, label="Step 2 of 2")
    elif screen == "mirror":
        settings_button()
        bw, bh, gap = s(200), s(72), s(16)
        x = w - pad - bw
        button((x, pad, bw, bh), "Wardrobe", "open:wardrobe", "accent")
        button((x, pad + bh + gap, bw, bh), "My outfit", "open:outfit")
        button((x, pad + 2 * (bh + gap), bw, bh), "Saved", "open:saved")
        if m.message[0]:
            message_card(*m.message)
    elif screen == "wardrobe":
        rect = panel()
        top = header(rect, "Wardrobe")
        x, _, pw, _ = rect
        gap = s(10)
        tw = (pw - 2 * pad - gap * (len(m.tabs) - 1)) // max(len(m.tabs), 1)
        for i, tab in enumerate(m.tabs):
            button(
                (x + pad + i * (tw + gap), top, tw, s(56)),
                tab,
                f"tab:{tab}",
                "accent" if tab == m.tab else "",
            )
        grid(rect, top + s(72), "Nothing here yet. Add clothes from the phone app.")
    elif screen == "outfit":
        rect = panel()
        top = header(rect, "My outfit")
        x, y, pw, ph = rect
        btn_h = s(64)
        bottom = y + ph - pad - btn_h - s(16)
        gap = s(14)
        n = max(len(m.wearing), 1)
        cw, ch = (pw - 2 * pad - gap * (n - 1)) // n, bottom - top
        for i, (slot, it) in enumerate(m.wearing):
            out.append(
                Widget(
                    "card",
                    (x + pad + i * (cw + gap), top, cw, ch),
                    ("Change " if it else "Choose ") + {"Tops": "top"}.get(slot, slot.lower()),
                    f"change:{slot}",
                    images=it.images if it else (),
                )
            )
        button((x + pad, y + ph - pad - btn_h, pw - 2 * pad, btn_h), "Save this outfit", "save", "accent")
    elif screen == "saved":
        rect = panel()
        top = header(rect, "Saved outfits")
        x, _, pw, _ = rect
        button((x + pad, top, pw - 2 * pad, s(52)), "Done" if m.editing else "Remove one", "edit")
        grid(rect, top + s(68), "No saved outfits yet. Save one from My outfit.")
    elif screen == "new":
        cw, ch = min(s(520), w - 2 * pad), min(s(620), h - 2 * pad)
        x, y = (w - cw - pad, (h - ch) // 2) if not tall else ((w - cw) // 2, h - ch - pad)
        out.append(Widget("panel", (x, y, cw, ch)))
        out.append(Widget("text", (x, y + s(18), cw, s(26)), "From your phone", style="muted"))
        out.append(
            Widget("text", (x + pad, y + s(52), cw - 2 * pad, s(46)), "New clothes are ready", style="title")
        )
        btn_h = s(68)
        img_top = y + s(116)
        out.append(
            Widget(
                "image",
                (x + pad, img_top, cw - 2 * pad, y + ch - pad - btn_h - s(16) - img_top),
                images=m.items[0].images if m.items else (),
            )
        )
        bw = (cw - 2 * pad - s(14)) // 2
        button((x + pad, y + ch - pad - btn_h, bw, btn_h), "Later", "later")
        button((x + pad + bw + s(14), y + ch - pad - btn_h, bw, btn_h), "Try it", "try", "accent")
    elif screen == "settings":
        if tall:
            rect = (pad, pad, w - 2 * pad, h - 2 * pad)
            out.append(Widget("panel", rect))
        else:
            rect = panel()
        top = header(rect, "Settings")
        x, y, pw, ph = rect
        rows = len(m.info) + len(m.options)
        room = y + ph - pad - top
        row = min(s(58), room // max(rows, 1))
        info_h = min(s(34), row)
        for label, value in m.info:
            out.append(Widget("text", (x + pad, top, pw // 2 - pad, info_h), label, style="key"))
            out.append(
                Widget(
                    "text", (x + pw // 2 - s(30), top, pw // 2 + s(30) - pad, info_h), value, style="value"
                )
            )
            top += info_h
        top += s(10)
        if m.options:
            row = min(s(58), (y + ph - pad - top) // len(m.options))
        for action, label, value in m.options:
            text = f"{label}:  {value}" if value else label
            button((x + pad, top, pw - 2 * pad, row - s(7)), text, action)
            top += row
    elif screen == "debug":
        _debug(m, w, h, s, out)
    elif screen == "error":
        out.append(Widget("shade", (0, 0, w, h)))
        cw, ch = min(s(640), w - 2 * pad), s(330)
        x, y = (w - cw) // 2, (h - ch) // 2
        out.append(Widget("panel", (x, y, cw, ch)))
        out.append(
            Widget("text", (x + pad, y + s(46), cw - 2 * pad, s(52)), "I can't see the camera", style="title")
        )
        out.append(
            Widget(
                "text",
                (x + pad, y + s(120), cw - 2 * pad, s(32)),
                "Check that the camera is plugged in,",
                style="body",
            )
        )
        out.append(
            Widget(
                "text",
                (x + pad, y + s(156), cw - 2 * pad, s(32)),
                "then start the mirror again.",
                style="body",
            )
        )
        bw = min(s(260), cw - 2 * pad)
        button((x + (cw - bw) // 2, y + ch - pad - s(68), bw, s(68)), "Settings", "open:settings", "accent")
    if m.toast:
        tw = min(s(520), w - 2 * pad)
        ty = h - s(66) if screen == "debug" else s(12)  # not over the debug buttons
        out.append(Widget("toast", ((w - tw) // 2, ty, tw, s(50)), m.toast))
    return out


def _debug(m: Model, w: int, h: int, s, out: list[Widget]) -> None:  # noqa: ANN001
    """Stage list on one side, the chosen stage's numbers on the other."""
    pad = s(22)
    x, y, pw, ph = pad, pad, w - 2 * pad, h - 2 * pad
    out.append(Widget("panel", (x, y, pw, ph)))
    out.append(Widget("text", (x + pad, y + pad, s(150), s(52)), "Debug", style="title"))
    bw, bh = s(130), s(52)
    out.append(Widget("button", (x + pw - pad - bw, y + pad, bw, bh), "Back", "open:settings"))
    out.append(
        Widget(
            "button",
            (x + pw - pad - 2 * bw - s(30), y + pad, bw + s(18), bh),
            "Save report",
            "save_report",
            "accent",
        )
    )
    level, text = headline(m.checks)
    top = y + pad + bh + s(12)
    out.append(Widget("row", (x + pad, top, pw - 2 * pad, s(56)), "Likely problem", "", level, detail=text))
    top += s(56) + s(12)
    bottom = y + ph - pad
    n = max(len(m.checks), 1)
    gap = s(6)
    sel = next((c for c in m.checks if c.key == m.debug_sel), None)
    if sel is None:
        sel = next((c for c in m.checks if c.level != "ok"), m.checks[0] if m.checks else None)
    if w >= h:
        lw = round((pw - 2 * pad) * 0.42)
        list_rect = (x + pad, top, lw, bottom - top)
        det = (x + pad + lw + s(14), top, pw - 2 * pad - lw - s(14), bottom - top)
    else:
        lh = round((bottom - top) * 0.47)
        list_rect = (x + pad, top, pw - 2 * pad, lh)
        det = (x + pad, top + lh + s(12), pw - 2 * pad, bottom - top - lh - s(12))
    row_h = min(s(64), (list_rect[3] - gap * (n - 1)) // n)
    for i, c in enumerate(m.checks):
        out.append(
            Widget(
                "row",
                (list_rect[0], list_rect[1] + i * (row_h + gap), list_rect[2], row_h),
                f"{i + 1}. {c.title}",
                f"dbg:{c.key}",
                c.level,
                value=1.0 if sel is not None and c.key == sel.key else 0.0,
                detail=c.summary if w >= h else "",  # a tall window has no room for a second line
            )
        )
    if sel is None:
        return
    dx, dy, dw, dh = det
    out.append(Widget("inner", det))
    out.append(Widget("text", (dx + pad, dy + s(10), dw - 2 * pad, s(40)), sel.title, style="title"))
    out.append(Widget("text", (dx + pad, dy + s(50), dw - 2 * pad, s(24)), f"Files: {sel.code}", style="key"))
    ly = dy + s(86)
    if w < h:
        out.append(Widget("text", (dx + pad, ly, dw - 2 * pad, s(30)), sel.summary, style="key"))
        ly += s(38)
    lines = list(sel.lines)
    room = dy + dh - s(10) - ly
    lh_ = max(min(s(30), room // max(len(lines), 1)), s(14))
    for key, value in lines[: max(room // lh_, 1)]:
        if key:
            out.append(Widget("text", (dx + pad, ly, dw // 2 - pad, lh_), key, style="key"))
            out.append(
                Widget("text", (dx + dw // 2 - s(20), ly, dw // 2 + s(20) - pad, lh_), value, style="value")
            )
        else:
            out.append(Widget("text", (dx + pad, ly, dw - 2 * pad, lh_), value, style="key"))
        ly += lh_


def hit(widgets: list[Widget], x: float, y: float) -> str | None:
    for wd in reversed(widgets):
        rx, ry, rw, rh = wd.rect
        if wd.action and rx <= x < rx + rw and ry <= y < ry + rh:
            return wd.action
    return None
