# Wind atlas

Pick any point on earth, any Swiss weather station or any airport, pull its
wind history, and see whether it is worth sailing — by month, by time of
day, and when, and at which of your spots, the wind you want turns up most.

Built with Streamlit on three sources, picked on the start screen:

- **ERA5** — ECMWF's reanalysis, hourly, 1940–present, 0.25° grid, anywhere.
  A new spot brings its last twenty years the moment you arrive; every year
  since 1940 follows on request, from Years in the filter.
- **AROME HD** — Météo-France's 1.5 km model over western Europe
  (37.5–55.4°N, 12°W–16°E), hourly since 13 November 2022, as
  [Open-Meteo](https://open-meteo.com/) archives it (CC BY 4.0). The first
  hours of each forecast run stitched together, not a reanalysis, and only
  a few years of it: a single odd summer carries weight.
- **MeteoSwiss** — measured hourly wind from the ~150 SwissMetNet stations,
  most since 1981 (open data, CC BY 4.0).
- **METAR** — the weather reports of ~5,900 airports worldwide, as archived
  by the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/),
  most hourly since the 1970s. One report an hour is kept, the one nearest
  the hour; years with only a few reports a day are left out.

The station maps show only stations by the water: within 20 km of the sea or
a lake, as [Natural Earth](https://www.naturalearthdata.com/) maps the
shores (public domain), and for MeteoSwiss not on a summit. A switch on the
start screen shows them all, for lakes too small for Natural Earth. A
MeteoSwiss station that measures no air temperature borrows it from the
nearest one that does, corrected for the difference in height.

A spot you have not named is called after the water it lies on, from
Natural Earth's named seas and lakes, and the town nearby, from
[GeoNames](https://www.geonames.org/) (towns of 15,000 people or more,
CC BY 4.0): "Lake Balaton near Tapolca", "Strait of Gibraltar, 26 km N of
Tangier".

Compare asks for your dates, then answers two things on one page. At
the top, with nothing to press, your other spots already stand side by
side with yours on those dates, in one table, best first, each with how
many more or fewer days it gets than yours: up to five of them, those in
the spot's own data first, AROME beside AROME. Each of your spots is a
chip above the table: click one to take it out or put it back. A click on
the map beside them adds the spot there, in the spot's own data or any
other, and a button adds the same place in each other source; a spot not
on disk yet downloads first. Below, When to go shows the best days of the year for your wind,
with your dates marked, and then your dates in full: at your spot, or at
whichever spot you click in the table.

A day counts, in the rating and in Compare alike, when your wind
holds for your hours in a row, the direction swings no more than you
allow, and every hour feels at least as warm as you ask, wind chill
counted (the Environment Canada and US National Weather Service index).
The panel on the left, Filter, holds all of it. Explore has no filter: it
shows the whole spot for your sport's own range and the usual hours.

Small print: Wind Atlas is for planning, not for navigation. It sums up
past records, model estimates and station readings with gaps and errors
of their own, and forecasts nothing. Use it at your own risk and check
the official forecasts and warnings before you go out; the author accepts
no liability for any loss or damage arising from its use. ERA5 contains
modified Copernicus Climate Change Service information, for which neither
the European Commission nor ECMWF is responsible; the app says so at the
bottom of every screen, with the credits the other sources ask for.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Fetching new ERA5 locations needs a free Copernicus account (MeteoSwiss
stations and airports need nothing). Put your token in `~/.cdsapirc`, or copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and fill it in.

## Deploy

1. Push to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), point a new app at
   this repo with `streamlit_app.py` as the entry point.
3. In **Settings → Secrets**, paste the contents of
   `.streamlit/secrets.toml.example` with your real token.

Note: the hosted filesystem is ephemeral. Locations committed under `data/`
are always available; anything downloaded from the running app disappears
when the app restarts.

Everyone who opens the hosted app shares that folder, so it is a cache, not
anybody's list. Which spots are yours lives in the page address instead
(`?spot=36.75_-8.25&spot=metar_LEPA`): bookmark it to keep them, send it to
share them. A spot whose record a restart has swept away stays in your list
and is fetched again when you open it.

## Layout

- `streamlit_app.py` — the whole app
- `data/wind_<lat>_<lon>.nc` — one cached ERA5 cell per file
- `data/arome_<lat>_<lon>.nc` — one AROME HD cell per file, in the same
  layout
- `data/station_<code>.nc` — one MeteoSwiss station per file, converted to
  the same layout (`u10`, `v10`, `t2m` on `valid_time`)
- `data/metar_<code>.nc` — one airport per file, in that same layout
- `data/locations.json` — names given to those cells and stations, shared
  by everyone; which spots are yours is in your link, not here
- `data/places.csv` — GeoNames towns, to name the cells you have not
- `data/shores.npy` — every coast and lake shore point, to the nearest
  0.01°; the app builds it from Natural Earth when it is missing
- `data/waters.npz` — the outlines of Natural Earth's named seas and lakes,
  to name spots after their water; built the same way
- `.streamlit/config.toml` — theme
