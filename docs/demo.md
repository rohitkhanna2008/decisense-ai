# Five-person judging demo

Use the local Streamlit dashboard and field logger, or the React map. All bundled corridor data is synthetic. Keep the demonstration to about five minutes.

The presentation PDF has slides on pages 1–14 and the research paper follows. Use pages 2–8 for the problem, architecture, index, map and benchmarks. Pages 9–13 cover privacy, next steps, IPstack, the chatbot and software tests. Page 14 links to the live dashboard.

For a reliable demo, open **Ask DeciSense AI** and ask why 117 synthetic logs exceed limits. The local guide works without a paid API call. DeepSeek returned HTTP 402 during the live check, so enable it only if the account has sufficient balance. The 100 test runs used mocked external AI responses.

## 1. Problem and audience — Rohit Khanna B.K

Short horns can be obscured by an average. Show the corridor map and explain how residents can flag locations for TNPCB and GCC to investigate. Point out the synthetic notice.

## 2. Data and calibration — Saipalaniappan T

Open the field logger. Show device calibration, coordinates, recording time and upload controls. Explain that Streamlit processes audio on the server and saves valid clips separately. Do not claim a field campaign. Use a synthetic example only if clearly identified.

## 3. Spatial scoring — Shree Mathi R S

Show a segment and its zone limit. Explain the distinction between per-log exceedances and interpolated segment estimates. At night with limit 55, compare Leq 62.56 with Lmax 70 and 88. The index is 19.7 and 49.8 respectively.

## 4. Interface and evaluation — Rajeshwari.V

Open Model & Compliance in React or show the Streamlit diagnostics. Explain the 150 synthetic clips, 96.0% accuracy and 0.901 macro F1. PA loudspeaker F1 is 0.625. React upload inspection does not run the Python classifier.

## 5. Evidence and next steps — Savitha Sri C S

Summarize what works and what needs validation. Explain that the index is a proposed score and field surveys and sleep-outcome studies remain pending.

## Judge questions

**Are these real measurements?** The bundled logs and benchmark clips are synthetic. The logger supports separate field imports; no field results are claimed.

**Why 117 breaches?** The default Streamlit view counts 117 of 150 synthetic logs above the applicable zone/time Leq limit. The React map counts interpolated segments and can show a different number.

**Does 31 mean people slept undisturbed?** No. The old card truncated the mean of integer scores to 31. The updated card reports the mean index and a low-index label. It does not measure sleep.

**How does privacy work?** Streamlit sends uploads to the server, where valid field clips can be stored. React parses WAV metadata locally. On-device DSP and automatic waveform deletion are planned.

**How reliable is the model?** The reported synthetic five-fold results are 96.0% accuracy and 0.901 macro F1. PA loudspeaker F1 is 0.625. Real-world accuracy remains unknown.

**Can this enforce noise rules?** No. Interpolated values and phone measurements need qualified field verification before regulatory use.

**What would you do next?** Collect consented, calibrated field recordings, evaluate by recording session and validate the index against sleep outcomes.
