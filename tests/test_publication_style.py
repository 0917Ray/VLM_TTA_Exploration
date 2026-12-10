"""Check publication rendering and the portable input contract."""
import copy
import csv
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publication_style import BAR_PALETTE, PUBLICATION_DEFAULTS, style_figure, tint_on_white, validate_publication


class PublicationStyleTest(unittest.TestCase):
    def test_opaque_interiors_and_staggered_markers(self):
        config = {'publication': copy.deepcopy(PUBLICATION_DEFAULTS)}
        figure, axis = plt.subplots()
        bar = axis.bar([1], [2], color=(0., .3, .32, .52)).patches[0]
        lines = [axis.plot([1, 2, 3, 4], [2, 3, 4, 5], marker='s', alpha=.8,
                           color=color)[0] for color in ['#004E51', '#971B49']]
        style_figure(figure, config)
        self.assertEqual(bar.get_facecolor()[-1], 1.)
        for line in lines:
            self.assertEqual(line.get_markerfacecolor()[-1], 1.)
            self.assertIsNone(line.get_alpha())
            self.assertEqual(line.get_marker(), 'o')
        self.assertFalse(set(lines[0].get_markevery()) & set(lines[1].get_markevery()))
        self.assertTrue(all(s.get_visible() and s.get_linewidth() == 2.5 for s in axis.spines.values()))
        plt.close(figure)

    def test_invalid_publication_controls_fail_with_field_name(self):
        for supplied, field in [({'marker_knockout': 'false'}, 'marker_knockout'),
                                ({'spine_width': True}, 'spine_width'),
                                ({'marker_face_alpha': 1.1}, 'marker_face_alpha'),
                                ({'knockuot': True}, 'knockuot')]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'publication.'+field):
                validate_publication({'publication': supplied})

    def test_moved_bundle_redraw_preserves_csv_bytes_and_mtime(self):
        plotter = importlib.import_module('12_plot_delta_energy_and_entropy')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source.csv'
            with source.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['stage', 'group', 'metric', 'quantity',
                                                            'count', 'mean', 'variance', 'std'])
                writer.writeheader()
                for stage, groups in plotter.GROUPS.items():
                    for i, group in enumerate(groups):
                        writer.writerow(dict(stage=stage, group=group, metric='energy', quantity='delta',
                                             count=2, mean=i*.123456789012345, variance=.01, std=.1))
            plotter.make_bundle(source, ROOT/'configs/visualization/12_delta_energy_and_entropy.yaml', root/'bundle')
            moved = root/'moved'
            shutil.move(root/'bundle', moved)
            source.unlink()
            data = moved/'chart_data.csv'
            before = (hashlib.sha256(data.read_bytes()).hexdigest(), data.stat().st_mtime_ns)
            config = moved/'plot_config.json'
            settings = json.loads(config.read_text())
            settings['publication']['spine_width'] = 3.
            config.write_text(json.dumps(settings))
            subprocess.run([sys.executable, str(moved/'plot_delta_energy_and_entropy.py'),
                            '--config', str(config)], cwd='/tmp', capture_output=True, text=True, check=True)
            self.assertEqual(before, (hashlib.sha256(data.read_bytes()).hexdigest(), data.stat().st_mtime_ns))
            self.assertEqual(len(list((moved/'png').glob('*.png'))), 2)
            self.assertEqual(len(list((moved/'pdf').glob('*.pdf'))), 2)

    def test_bar_green_and_red_align_with_loss_accuracy_reference(self):
        import yaml
        from matplotlib.colors import to_rgba

        self.assertEqual(BAR_PALETTE, ['#9BBEC0', '#4C79A2', '#CC95A1', '#80587E', '#971B49'])
        expected_green = tint_on_white('#9BBEC0', 0.52)
        expected_red = tint_on_white('#971B49', 0.52)

        transition_cfg = yaml.safe_load((ROOT / 'configs/visualization/5_tpt_transition_stats.yaml').read_text())
        self.assertEqual(transition_cfg['colors']['direction'][:2], ['#971B49', '#9BBEC0'])
        for group in ('accuracy', 'loss', 'direction', 'rates'):
            self.assertNotIn('#004E51', [c.upper() for c in transition_cfg['colors'][group]])

        loss_acc_cfg = yaml.safe_load((ROOT / 'configs/visualization/13_tpt_loss_accuracy.yaml').read_text())
        self.assertEqual(loss_acc_cfg['bars']['highlight_color'], '#971B49')
        self.assertEqual(loss_acc_cfg['bars']['base_face_color'], '#9BBEC0')
        self.assertEqual(loss_acc_cfg['bars']['face_alpha'], 0.52)

        figure, axis = plt.subplots()
        bars = axis.bar([0, 1], [88.2, 11.8],
                        color=[to_rgba('#971B49', 0.52), to_rgba('#9BBEC0', 0.52)])
        style_figure(figure, {'publication': copy.deepcopy(PUBLICATION_DEFAULTS)})
        self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(bars.patches[0].get_facecolor(), expected_red)))
        self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(bars.patches[1].get_facecolor(), expected_green)))
        plt.close(figure)


if __name__ == '__main__':
    unittest.main()
