# MURAG

Extract all information (text, tables, images) from PDFs using MURAG-style vision and LLM prompts.

## Features
- Extracts text, tables, and images from all PDFs in the `pdfs/` folder.
- Uses Google Gemini (API key loaded from environment variable) for vision-based image/table summaries (MURAG style).
- Outputs a single readable text file (`out/full_murag.txt`) with all extracted and described content.
- No CSV output—just a human-readable summary.

## Usage
1. Place your PDFs in the `pdfs/` folder (create it if it doesn't exist).
2. Install requirements:
   ```
   pip install -r requirements.txt
   ```
3. Set your Google API key as an environment variable:
   - On Windows (PowerShell):
     ```
     $env:GOOGLE_API_KEY = "your-key-here"
     ```
   - Or create a `.env` file (not committed to git) with:
     ```
     GOOGLE_API_KEY=your-key-here
     ```
4. Run the script:
   ```
   python extract_pdf_unified_csv.py
   ```
5. The output will be in `out/full_murag.txt`.

## Requirements
- Python 3.8+
- Packages: pandas, pdfplumber, PyMuPDF, google-generativeai, tqdm, Pillow

## Notes
- The Google Gemini API key is now loaded from the environment for security.
- MURAG-style prompts are used for image/table summaries.
- For best results, use high-quality PDFs with selectable text and clear images/tables.

---

MIT License
