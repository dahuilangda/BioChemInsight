import tempfile
import unittest
from pathlib import Path
import fitz
from utils.table_regions import table_windows

class TableRegionsTest(unittest.TestCase):
    def test_repeated_blocks_are_split_without_losing_source_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            document=fitz.open();page=document.new_page(width=600,height=800)
            left,top,width,step=40,100,520,18
            for column in range(9):page.draw_line((left+column*width/8,top),(left+column*width/8,top+step*29),width=.7)
            for row in range(30):page.draw_line((left,top+row*step),(left+width,top+row*step),width=.7)
            for column in range(8):page.insert_text((left+column*width/8+3,top+12),'ID' if column%2==0 else 'Value',fontsize=8)
            for row in range(28):
                for group in range(4):page.insert_text((left+group*width/4+3,top+step*(row+1)+12),str(group*28+row+1),fontsize=8)
            image=Path(temporary)/'page.png';page.get_pixmap(dpi=180).save(image)
            windows=table_windows(page,image,Path(temporary)/'windows')
            self.assertTrue(windows)
            for group in range(4):
                selected=[item for item in windows if item['group_index']==group]
                self.assertEqual(sum(item['row_end']-item['row_start'] for item in selected),28)
                self.assertEqual(selected[0]['row_start'],1)
                self.assertEqual(selected[-1]['row_end'],29)
            document.close()
    def test_narrow_side_by_side_blocks_are_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            document=fitz.open();page=document.new_page(width=600,height=800)
            step=18
            for left,width in ((30,130),(235,130),(440,130)):
                for column in range(3):page.draw_line((left+column*width/2,100),(left+column*width/2,100+step*18),width=.7)
                for row in range(19):page.draw_line((left,100+row*step),(left+width,100+row*step),width=.7)
                for row in range(18):page.insert_text((left+3,100+step*(row+1)+12),str(row+1),fontsize=8)
            image=Path(temporary)/'page.png';page.get_pixmap(dpi=180).save(image)
            windows=table_windows(page,image,Path(temporary)/'windows')
            self.assertEqual(sorted({item['table_index'] for item in windows}),[0,1,2])
            self.assertTrue(all(item['row_start']==1 for item in windows))
            document.close()
    def test_title_row_stays_in_the_header_of_every_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            document=fitz.open();page=document.new_page(width=600,height=800)
            left,top,width,step=60,100,480,22
            for column in range(1,4):page.draw_line((left+column*width/4,top+2*step),(left+column*width/4,top+step*16),width=.7)
            page.draw_line((left,top),(left,top+step*16),width=.7);page.draw_line((left+width,top),(left+width,top+step*16),width=.7)
            for row in range(2,17):page.draw_line((left,top+row*step),(left+width,top+row*step),width=.7)
            page.draw_line((left,top),(left+width,top),width=.7)
            page.insert_text((left+10,top+15),'Table 3: Binding data',fontsize=9)
            image=Path(temporary)/'page.png';page.get_pixmap(dpi=180).save(image)
            windows=table_windows(page,image,Path(temporary)/'windows')
            self.assertTrue(windows)
            self.assertEqual({(item['header_rows'],item['row_start']) for item in windows},{(2,2)})
            self.assertEqual(windows[0]['row_end'],15)
            document.close()
    def test_plain_page_does_not_become_a_table(self):
        with tempfile.TemporaryDirectory() as temporary:
            document=fitz.open();page=document.new_page();page.insert_text((40,80),'Document prose without a table.')
            image=Path(temporary)/'page.png';page.get_pixmap().save(image)
            self.assertEqual(table_windows(page,image,Path(temporary)/'windows'),[])
            document.close()
if __name__=='__main__':unittest.main()
