import fitz  # PyMuPDF
import os

PAPERS_DIR = "."
IMAGES_DIR = "./evaluation"

DPI = 200


def convert_pdf(pdf_path):

    paper_id = os.path.basename(pdf_path).replace(".pdf", "")

    output_dir = os.path.join(
        IMAGES_DIR,
        paper_id
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    print(f"\nConverting {paper_id}...")

    try:

        doc = fitz.open(pdf_path)

        for page_index in range(len(doc)):

            page = doc.load_page(page_index)

            pix = page.get_pixmap(
                dpi=DPI
            )

            image_path = os.path.join(
                output_dir,
                f"page-{page_index + 1}.jpg"
            )

            pix.save(image_path)

        print(
            f"Saved {len(doc)} pages"
        )

    except Exception as e:

        print(
            f"Failed to convert {paper_id}:",
            str(e)
        )


def main():

    os.makedirs(
        IMAGES_DIR,
        exist_ok=True
    )

    pdf_files = [

        f for f in os.listdir(
            PAPERS_DIR
        )

        if f.endswith(".pdf")
    ]

    print(
        "Total PDFs:",
        len(pdf_files)
    )

    for pdf_file in pdf_files:

        pdf_path = os.path.join(
            PAPERS_DIR,
            pdf_file
        )

        convert_pdf(pdf_path)

    print("\nAll PDFs processed")


if __name__ == "__main__":

    main()