"""Helper to list/extract embedded PNG figures from executed notebooks, for
building presentation/summary_slides.tex. Not part of the analysis codebase
-- a one-off tool for this presentation.
"""
import base64
import json
import sys

NB_DIR = '/home/links/sit204/project_specific_codes/google_dinosaur/dinosaur/notebooks/jupiter'


def list_images(nb_name):
  nb = json.load(open(f'{NB_DIR}/{nb_name}'))
  for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
      continue
    n_imgs = sum(1 for o in c.get('outputs', [])
                 if o.get('output_type') == 'display_data' and 'image/png' in o.get('data', {}))
    if n_imgs:
      src_head = ''.join(c['source'])[:70].replace('\n', ' ')
      print(f'{i:4d}  ({n_imgs} img)  {src_head}')


def save_image(nb_name, cell_index, out_path, img_index=0):
  nb = json.load(open(f'{NB_DIR}/{nb_name}'))
  c = nb['cells'][cell_index]
  imgs = [o for o in c.get('outputs', [])
          if o.get('output_type') == 'display_data' and 'image/png' in o.get('data', {})]
  data = imgs[img_index]['data']['image/png']
  with open(out_path, 'wb') as f:
    f.write(base64.b64decode(data))
  print(f'wrote {out_path}')


if __name__ == '__main__':
  if sys.argv[1] == 'list':
    list_images(sys.argv[2])
  elif sys.argv[1] == 'save':
    save_image(sys.argv[2], int(sys.argv[3]), sys.argv[4],
               int(sys.argv[5]) if len(sys.argv) > 5 else 0)
