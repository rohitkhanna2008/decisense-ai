# DeciSense AI

Short noise bursts can be missed by average sound levels. DeciSense maps estimated noise exceedances and a proposed Sleep-Disruption Index along the Chennai NH-48 study corridor so residents can flag locations and TNPCB and GCC can prioritize surveys.

## Run locally

Use Python 3.10+ and install the dependencies in a virtual environment.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the field logger in a separate terminal with

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/data_pipeline/field_capture_ui.py --server.port 8502
```

The React map is also available from `web` with Node.js 24 and npm.

```powershell
npm install
npm run dev
```

Run those npm commands inside `web`. The React app uses bundled data and does not run the Python classifier. Its audio check parses WAV metadata and shows a selected synthetic benchmark profile for uploads. It does not classify the uploaded recording.

## Data and results

The bundled corridor CSV contains 150 **synthetic** logs and the five benchmark WAVs are generated examples. The street map contains interpolated estimates from synthetic inputs. There is no live sensor feed or verified field campaign.

The reported five-fold evaluation on 150 synthetic clips has 96.0% accuracy and 0.901 macro F1. PA loudspeaker is weak at F1 0.625 and recall 0.455. These results do not establish performance on real recordings. The saved report is in `outputs/model_evaluation_report.json`.

In Streamlit, the default all-hours view counts 117 of 150 synthetic logs with Leq above the applicable zone and time limit. Its index card averages per-log scores. Earlier integer rounding and truncation produced 31/100; scores now retain one decimal and the card labels the mean as a low index. The updated all-hours mean is 31.4/100. Filters change the count and mean. The React map defaults to night and counts visible interpolated street segments, a different denominator.

## Index

`S = min(100, W * (2 * max(0, Leq - limit) + 1.5 * max(0, Lmax - Leq - 10)))`

W is 1.3 from 22:00 inclusive to 06:00 exclusive and 1 otherwise. At a 55 dB limit, 62.0 dB with no impulse gives 18.2. At 62.56 dB with no impulse it gives 19.7. With Lmax 88.0 dB the crest is 25.44 dB and the index rounds to 49.8. An exact 25.4 dB crest at Leq 62.56 gives 49.7 to one decimal. The analytical figure is illustrative.

## Architecture

Python loads the generated logs, applies zone/time limits and computes the index. The geospatial engine uses nearest-neighbor inverse-distance weighting to estimate street values. Streamlit presents the map and audio diagnostics. The React app reads bundled CSV and GeoJSON and provides its own browser-side calculations. The Python field logger validates recordings, computes calibrated levels and stores separate field logs.

## Ask DeciSense AI

Open **Ask DeciSense AI** on the Streamlit dashboard. The local guide answers common questions about the current synthetic metrics, map, index, benchmarks and privacy without an API key.

For generated responses, add `DEEPSEEK_API_KEY = "YOUR_DEEPSEEK_KEY"` to Streamlit Secrets or set the same server environment variable locally. Keep the key out of Git. Enable **DeepSeek responses** in the panel before sending a question. The server sends the question, recent chat messages and aggregate synthetic dashboard values to [DeepSeek](https://api-docs.deepseek.com/) using its OpenAI-compatible chat endpoint. The `openai` Python package is used as a client for that endpoint. The app does not attach audio, IP lookup results or recording coordinates. Avoid entering personal information. API usage may incur charges and is subject to DeepSeek's data policies.

The app limits AI attempts to 10 per Streamlit session and falls back to the local guide on errors. Set project spending limits and access controls before making the app public, since sessions can be restarted. Chat history is held in the Streamlit session and can be cleared in the panel.

## Import a field recording

1. Obtain recording consent and run the field logger on a trusted server.
2. In Device SLM Calibration, enter the device name, reference meter reading and raw dBFS reading, then save the calibration.
3. Select the device, enter the actual coordinates and local recording date/time, choose the zone and observed source, and upload or record audio.
4. Process the sample and inspect the Monitored Logs tab. Valid standardized clips and metadata are saved under `data/field/`, separately from synthetic data. Field logs are not automatically added to the map.

Streamlit uploads and processing occur on the server and valid clips are retained there. Restrict access and manage retention yourself. React browser inspection stays local. On-device DSP and automatic deletion of raw audio are planned.

## Limitations

The index is a heuristic, not a validated measure of awakenings or a clinical prediction. Interpolated exceedances are estimates, not enforcement findings. Phone calibration, location and zone assignment require verification. Real-world validation, grouped evaluation by recording session and sleep outcomes remain future work. The paper and presentation were refreshed to identify synthetic evidence. Some architecture diagrams describe planned components. Use this README and [the demo guide](docs/demo.md) for current implementation details.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
cd web
node --experimental-strip-types --test tests-sleep-index.mjs
npm run build
```

Regenerate the analytical figure with `py scripts/plot_analytical.py`. Dataset generation with `py src/generate_synthetic_data.py` overwrites bundled synthetic files, so run it only when intentionally regenerating them.

## Geographic data sources

The bundled `data/apilayer_countries.json` matches
[APILayer geolocationapi countries.json](https://github.com/apilayer/geolocationapi/blob/master/data/countries.json).
The verified Git blob is `05ec5fb6598f13d564aedb0fb7646d5707688f8c` with 249 entries.
Country bounding boxes are coarse rectangles and do not establish whether a
point lies within a country or a street. The bundled table is a snapshot.

The dashboard can optionally query
[APILayer IPstack](https://docs.apilayer.com/apilayer/docs/quickstart-guide-7).
Set `APILAYER_IPAPI_KEY` in the server environment or Streamlit Community Cloud
secrets before using the public-IP lookup button. Keep the key out of Git.
The entered IP is sent to IPstack only when the button is pressed. The existing `APILAYER_IPAPI_KEY` secret name is retained for compatibility and must contain your APILayer access key with IPstack access. IP-derived
coordinates are approximate and cannot validate a recording's GPS location.
Without a key, the dashboard shows the selected local country profile only.
The archived [freegeoip repository](https://github.com/apilayer/freegeoip)
documents the deprecation of the hosted legacy service. A separately hosted
legacy endpoint remains available to callers that explicitly configure
`DECISENSE_FREEGEOIP_URL` and enable network access.
