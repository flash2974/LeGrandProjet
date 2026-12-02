"""Create a screen-ready PDF from the verified PPTX's rendered slides."""

from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader


def main():
    slides=sorted(Path('tmp/presentation_build').glob('final_*.png'))
    assert len(slides)==10
    output=Path('outputs/presentation/CLAP_presentation_2_decembre.pdf')
    pdf=canvas.Canvas(str(output),pagesize=(960,540))
    pdf.setTitle('Robustesse de CLAP au bruit et au débruitage spectral')
    pdf.setAuthor('Tony Touak et Nathan Domenichini')
    for slide in slides:
        pdf.drawImage(ImageReader(str(slide)),0,0,width=960,height=540)
        pdf.showPage()
    pdf.save()
    print(output)


if __name__=='__main__':main()
