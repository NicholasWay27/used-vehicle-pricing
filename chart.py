"""Write a self-contained figure from the rebuilt analysis."""
from html import escape

INK, TEAL, RUST, GRAY = "#162f46", "#006e69", "#b04c19", "#486175"


def figure(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="470" '
           'viewBox="0 0 940 470" role="img" aria-labelledby="title">',
           '<rect width="940" height="470" rx="14" fill="#f5f8fa"/>']

    def label(x, y, text, size=18, color=INK, weight=400, anchor="start"):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,sans-serif" '
                   f'font-size="{size}" fill="{color}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(text)}</text>')

    def line(x, y, x2, y2, color="#cedae2", width=1):
        svg.append(f'<line x1="{x:.1f}" x2="{x2:.1f}" y1="{y:.1f}" y2="{y2:.1f}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    def dot(x, y, color):
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{color}" '
                   'stroke="#fff" stroke-width="2"/>')

    svg.append('<title id="title">Held-out root mean squared error in dollars for five folds</title>')
    label(34, 46, "Mileage reduces error in every validation fold", 29, INK, 700)
    label(34, 78, "Root mean squared error in USD   /   Lower is better", 19, GRAY)
    colors = [GRAY, TEAL, RUST]
    for x, color, name in zip([44, 265, 520], colors,
                              ["Year only", "Year + mileage", "Year + mileage + city"]):
        dot(x, 117, color)
        label(x + 17, 123, name, 18, color, 700)

    def position(value):
        return 192 + (value - 1800) * 0.66

    for tick in range(1800, 2801, 200):
        x = position(tick)
        line(x, 151, x, 390)
        label(x, 416, f"${tick:,}", 17, GRAY, 400, "middle")
    series = [folds for _, folds in data]
    for i, values in enumerate(zip(*series), 1):
        y = 173 + (i - 1)*49
        label(36, y + 6, f"Fold {i}", 19, INK, 700)
        line(position(values[0]), y, position(values[1]), y, "#9eb8c2", 3)
        for value, offset, color in zip(values, [0, -8, 8], colors):
            dot(position(value), y + offset, color)
    year, mileage, city = [pooled for pooled, _ in data]
    label(34, 452, f"Pooled error   /   Year  ${year:,.0f}       + Mileage  ${mileage:,.0f}"
          f"       + City  ${city:,.0f}", 19, INK, 700)
    svg.append("</svg>")
    return "\n".join(svg) + "\n"
