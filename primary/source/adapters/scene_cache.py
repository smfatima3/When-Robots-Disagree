"""Private, exact dependency-closure view of shared immutable scene assets."""
import json
from pathlib import Path

def isolated_scene_config(scene):
    manifest=json.loads(Path('/evidence/assets/manifests',scene+'.json').read_text())
    root=Path('/tmp/safebelief_scenes',scene)
    for name in manifest['files']:
        source=Path('/evidence/assets/hssd-hab',name)
        target=root/name
        if not source.is_file():raise FileNotFoundError(str(source))
        if source.stat().st_size!=manifest['files'][name]['bytes']:raise ValueError('Asset size changed: '+name)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(source)
    return root/'hssd-hab.scene_dataset_config.json'
