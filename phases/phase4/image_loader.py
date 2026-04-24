# phase4/image_loader.py

import os
MAX_PAGES_PER_ATTEMPT = 5

class ImageLoader:

    """
    Loads page images corresponding to
    the selected traversal node.

    Phase-4 uses these images for
    Gemma Vision verification.
    """

    def __init__(
        self,
        images_folder="rag-paper"
    ):

        self.images_folder = images_folder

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

            filename = (
                f"page-{page_num}.jpg"
            )

            filepath = os.path.join(
                self.images_folder,
                filename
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