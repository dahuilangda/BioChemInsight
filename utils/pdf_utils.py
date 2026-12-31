import os

import fitz

from .file_utils import create_directory



def split_pdf_to_images(input_path, images_dir, page_start=1, page_end=None):
    create_directory(images_dir)

    with open(input_path, 'rb') as file:
        doc = fitz.open(file)
        try:
            if page_end is None:
                page_end = len(doc)

            for page_num in range(page_start - 1, page_end):
                output_file = os.path.join(images_dir, f'page_{page_num+1}.png')
                page = doc.load_page(page_num)
                matrix = fitz.Matrix(2, 2)
                pix = page.get_pixmap(matrix=matrix, clip=page.rect)
                pix.save(output_file, 'png')
                pix = None
                page = None
                if ((page_num - (page_start - 1) + 1) % 8) == 0:
                    try:
                        import gc
                        gc.collect()
                    except Exception:
                        pass
        finally:
            doc.close()
