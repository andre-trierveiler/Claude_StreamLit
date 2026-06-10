import plotly.express as px

PALETTE = {
    "call":       "#378ADD",
    "put":        "#D85A30",
    "atm":        "#3B6D11",
    "cdi":        "#BA7517",
    "taxa_di":    "#3B6D11",
    "neutro":     "#888780",
    "background": "#FFFFFF",
    "grid":       "rgba(200,200,200,0.3)",
    "agregado":   "#222222",
    "series":     px.colors.sample_colorscale("Turbo", [i / 19 for i in range(20)]),
}
