def _centers(mask,axis,minimum):
    import numpy as np
    hits=np.flatnonzero((mask>0).sum(axis=axis)>=minimum)
    groups=[]
    for index in hits:
        if not groups or index-groups[-1][-1]>3:groups.append([int(index)])
        else:groups[-1].append(int(index))
    return [round(sum(group)/len(group)) for group in groups]


def _grids(image):
    import cv2
    import numpy as np
    gray=np.asarray(image.convert('L'))
    binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,31,12)
    horizontal=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(30,image.width//30),1)))
    vertical=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(30,image.height//35))))
    contours,_=cv2.findContours(cv2.bitwise_or(horizontal,vertical),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    grids=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        rows=[y+v for v in _centers(horizontal[y:y+h,x:x+w],1,w*.65)]
        columns=[x+v for v in _centers(vertical[y:y+h,x:x+w],0,h*.65)]
        if len(rows)>=4 and len(columns)>=3:grids.append((x,y,w,h,rows,columns))
    grids.sort(key=lambda grid:(grid[1],grid[0]))
    return grids


def index_sequence_regions(path):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from utils.source_geometry import source_box

    image = Image.open(path).convert('RGB')
    ink = np.asarray(image.convert('L')) < 165
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    regions = {}

    def label(x, y, text):
        draw.text((x, y), text, '#095bcb', font, anchor='mm')

    row_number = 0
    for x, y, w, h, rows, columns in _grids(image):
        if x < 44 or y < 22:
            continue
        ink[y:y+h, x:x+w] = False
        for j, (left, right) in enumerate(zip(columns, columns[1:])):
            label((left + right) / 2, y - 11, f'C{j}')
        for top, bottom in zip(rows, rows[1:]):
            label(x - 23, (top + bottom) / 2, f'R{row_number}')
            for j, (left, right) in enumerate(zip(columns, columns[1:])):
                regions[f'R{row_number}C{j}'] = source_box([left, top, right, bottom], *image.size)
            row_number += 1

    pixels = np.flatnonzero(ink.sum(axis=1) >= 7)
    line = 0
    for band in np.split(pixels, np.flatnonzero(np.diff(pixels) > 4) + 1):
        if not 6 <= len(band) <= image.height / 22:
            continue
        top, bottom = int(band[0]), int(band[-1]) + 1
        xs = np.flatnonzero(ink[top:bottom].sum(axis=0) >= 2)
        if not len(xs) or xs[0] < 48:
            continue
        address = f'L{line}'
        label(25, (top + bottom) / 2, address)
        regions[address] = source_box([int(xs[0]), top, int(xs[-1]) + 1, bottom], *image.size)
        line += 1
    image.save(path)
    return regions
