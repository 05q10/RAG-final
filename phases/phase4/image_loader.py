# phase4/image_loader.py

import os
MAX_PAGES_PER_ATTEMPT = 5

class ImageLoader:

    """
    Loads page images corresponding to
    the selected traversal node.

    Phase-4 uses these images for
    Gemma Vision verification.

    Paths are resolved as:
        evaluation/{paper_name}/page-{number}.jpg
    """

    def __init__(
        self,
        paper_name
    ):

        self.paper_name = paper_name

    # =========================
    # LOAD IMAGE RANGE
    # =========================

    def load_images(
        self,
        page_start,
        page_end
    ):

        if page_start is None or page_end is None:

            raise ValueError(
                "Invalid page range."
            )

        if page_start > page_end:

            raise ValueError(
                "page_start must be <= page_end"
            )

        images = []

        page_count = (
            page_end
            - page_start
            + 1
        )

        if page_count > MAX_PAGES_PER_ATTEMPT:

            page_end = (
                page_start
                + MAX_PAGES_PER_ATTEMPT
                - 1
            )

        for page_num in range(
            page_start,
            page_end + 1
        ):

            filepath = os.path.join(
                os.getenv("HIPATH_IMAGE_ROOT", "qasper"),
                self.paper_name,
                f"page-{page_num}.jpg"
            )

            if not os.path.exists(filepath):

                raise FileNotFoundError(
                    f"Missing image: {filepath}"
                )

            images.append(filepath)

        return images

    # =========================
    # DEBUG PRINT
    # =========================

    def print_images(
        self,
        images
    ):

        print("\nImages selected:\n")

        for img in images:

            print("-", img)