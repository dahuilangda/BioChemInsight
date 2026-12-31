from pathlib import Path
import re
import unicodedata


def _centers(mask,axis,minimum):
    import numpy as np
    hits=np.flatnonzero((mask>0).sum(axis=axis)>=minimum)
    groups=[]
    for index in hits:
        if not groups or index-groups[-1][-1]>3:groups.append([int(index)])
        else:groups[-1].append(int(index))
    return [round(sum(group)/len(group)) for group in groups]


def paddle_grids(layout, width, height):
    if not layout.get('width') or not layout.get('height'):
        return
    for table in layout.get('table_res_list') or []:
        boxes = table.get('cell_box_list') if isinstance(table, dict) else None
        if not boxes or not all(isinstance(box, list) and len(box) == 4 for box in boxes):
            continue
        if not all(isinstance(v, (int, float)) for box in boxes for v in box):
            continue
        columns = sorted({round(x * width / layout['width']) for box in boxes for x in box[::2]})
        rows = sorted({round(y * height / layout['height']) for box in boxes for y in box[1::2]})
        if len(rows) < 3 or len(columns) < 3 or (len(rows)-1)*(len(columns)-1) != len(boxes):
            continue
        if 0 <= columns[0] < columns[-1] <= width and 0 <= rows[0] < rows[-1] <= height:
            yield columns[0], rows[0], columns[-1]-columns[0], rows[-1]-rows[0], rows, columns


def _grids(image, layout=None):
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
        if w<image.width*.25 or w*h<image.width*image.height*.035:continue
        rows=[y+v for v in _centers(horizontal[y:y+h,x:x+w],1,w*.65)]
        columns=[x+v for v in _centers(vertical[y:y+h,x:x+w],0,h*.65)]
        if len(rows)>=4 and len(columns)>=3:grids.append((x,y,w,h,rows,columns))
    if not grids and layout:
        grids.extend(paddle_grids(layout, image.width, image.height))
    grids.sort(key=lambda grid:(grid[1],grid[0]))
    return grids


def _separators(image,bounds,columns):
    import numpy as np
    left,top,right,bottom=bounds
    band=np.asarray(image.convert('L').crop((left+2,top+3,right-2,bottom-3)))
    if band.size==0 or not columns:return False
    ink=(band<128).mean(axis=0)
    return any(ink[col-left-2:col-left+3].max()>.6 for col in columns if left<col<right)


def table_windows(page,image_path,output_dir,max_rows=24,max_cells=64,*,layout=None):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.open(image_path).convert('RGB')
    grids = _grids(image, layout)
    if not grids:return []
    words=page.get_text('words');sx=image.width/page.rect.width;sy=image.height/page.rect.height
    context=' '.join(str(word[4]) for word in words if not any(x<=((word[0]+word[2])/2*sx)<=x+w and y<=((word[1]+word[3])/2*sy)<=y+h for x,y,w,h,_,_ in grids))[:5000]
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    windows=[]
    for table_index,(x,y,w,h,rows,columns) in enumerate(grids):
        headers=[]
        for left,right in zip(columns,columns[1:]):
            text=' '.join(str(word[4]) for word in words if left<((word[0]+word[2])/2*sx)<right and rows[0]<((word[1]+word[3])/2*sy)<rows[1])
            headers.append(re.sub(r'\W+','',unicodedata.normalize('NFKC',text).casefold()))
        repeat=[i for i,text in enumerate(headers) if headers and headers[0] and text==headers[0]]
        stride=repeat[1] if len(repeat)>1 else len(headers)
        groups=[(i,min(i+stride,len(headers))) for i in range(0,len(headers),stride)] if stride>0 and repeat==list(range(0,len(headers),stride)) else [(0,len(headers))]
        title_rows=int(len(rows)>4 and not _separators(image,(x,rows[0],x+w,rows[1]),columns[1:-1]))
        for group_index,(first,last) in enumerate(groups):
            limit=max(1,min(max_rows,max_cells//max(1,last-first)))
            for start in range(1+title_rows,len(rows)-1,limit):
                end=min(len(rows)-1,start+limit)
                left,right=columns[first],columns[last]
                header=image.crop((left,rows[0],right+2,rows[1+title_rows]+2))
                body=image.crop((left,rows[start],right+2,rows[end]+2))
                margin, top = 76, 36
                offset = top + header.height + 8
                combined = Image.new('RGB', (margin + body.width, offset + body.height), 'white')
                combined.paste(header, (margin, top))
                combined.paste(body, (margin, offset))
                draw = ImageDraw.Draw(combined)
                font = ImageFont.load_default(size=17)
                row_bounds = {}
                column_bounds = {}
                for i in [*range(1+title_rows), *range(start, end)]:
                    y0, y1 = rows[i:i+2]
                    center = top + (y0+y1)/2 - rows[0] if i <= title_rows else offset + (y0+y1)/2 - rows[start]
                    draw.text((margin/2, center), f'R{i}', '#245baa', font, anchor='mm')
                    row_bounds[f'R{i}'] = [y0/image.height, y1/image.height]
                for i in range(first, last):
                    x0, x1 = columns[i:i+2]
                    draw.text((margin + (x0+x1)/2 - left, top/2), f'C{i}', '#245baa', font, anchor='mm')
                    column_bounds[f'C{i}'] = [x0/image.width, x1/image.width]
                path=output/f'table_{table_index}_group_{group_index}_rows_{start}_{end}.png';combined.save(path)
                windows.append({'image':str(path),'table_index':table_index,'group_index':group_index,'row_start':start,'row_end':end,'header_rows':1+title_rows,
                    'source_region':f'grid:{table_index}:columns:{first}-{last}:rows:{start}-{end}',
                    'bbox':[left/image.width,rows[start]/image.height,right/image.width,rows[end]/image.height],
                    'context':context, 'rows':row_bounds, 'columns':column_bounds})
    return windows


def cell_source(window, row, column):
    if row.get('grid_row') and column.get('grid_column') and not (row.get('grid_column') or column.get('grid_row')):
        row_id, column_id = row['grid_row'], column['grid_column']
    elif row.get('grid_column') and column.get('grid_row') and not (row.get('grid_row') or column.get('grid_column')):
        row_id, column_id = column['grid_row'], row['grid_column']
    else:
        return {}
    if not isinstance(row_id, str) or not isinstance(column_id, str):
        return {}
    ys = window.get('rows', {}).get(row_id)
    xs = window.get('columns', {}).get(column_id)
    if row_id == 'R0' and window.get('row_start', 1) > 1:
        return {}
    if not xs or not ys:
        return {}
    return {'source_cell': {
        'table': window['table_index'], 'row': row_id, 'column': column_id,
        'box': [xs[0], ys[0], xs[1], ys[1]],
    }}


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
