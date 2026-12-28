# AI-Powered Real Estate Research Assistant (RAG)

An AI-powered Streamlit app that answers questions from NHB RESIDEX housing price reports and displays source citations.

## Technologies
- Python
- pypdf
- scikit-learn
- Sentence Transformers
- Hugging Face FLAN-T5
- Streamlit

## Workflow
1. Extract text from PDFs and divide it into chunks.
2. Generate embeddings and retrieve relevant passages.
3. Generate answers using FLAN-T5.
4. Display the answer, source filename, page number and supporting text.

## Tested Results
- June 2026: 7.0% year-on-year housing price increase.
- September 2026: 9.6% year-on-year housing price increase.
- December 2026: information not available in the reports.

## Run Locally
1. Install dependencies: `python -m pip install -r requirements.txt`
2. Download both reports from the links below into the data folder. Save the June report as National-Press-Release-RESIDEX-Jun26_v1.pdf and the September report as september_2026.pdf.
3. Run `python data/research_assistant.py` to generate chunks.json.
4. Run `python -m streamlit run data/app.py`.

## Data Sources
- [NHB RESIDEX June 2026](https://www.nhb.org.in/wp-content/uploads/2026/09/National-Press-Release-RESIDEX-Jun26_v1.pdf)
- [NHB RESIDEX September 2026](https://www.nhb.org.in/wp-content/uploads/2026/12/National-Press-Release-RESIDEX-Sep26.pdf)

## Limitations
This prototype uses two reports only. It is not a general property valuation or forecasting tool.

## Author
Darshit Itawdiya