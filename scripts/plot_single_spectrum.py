from pathlib import Path
import argparse,csv,yaml
try:
    from spectrum_renderer import draw_pair
except ModuleNotFoundError:
    import importlib
    draw_pair = importlib.import_module('8_plot_tpt_prompt_svd').draw_pair
parser=argparse.ArgumentParser()
parser.add_argument('--config',type=Path,default=Path(__file__).with_name('sample_config.yaml'))
a=parser.parse_args();config=yaml.safe_load(a.config.read_text())
with (a.config.parent/config['data']['input']).open() as f:rows=list(csv.DictReader(f))
draw_pair([float(r['before']) for r in rows],[float(r['after']) for r in rows],
          'Saved selected sample spectrum',a.config.parent/'sample_000001',config)
