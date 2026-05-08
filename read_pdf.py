import pypdf
import sys

def read_pdf(file_path):
    try:
        with open(file_path, "rb") as file:
            reader = pypdf.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            print(text)
    except Exception as e:
        print(f"Error: {e}")

read_pdf(sys.argv[1])
