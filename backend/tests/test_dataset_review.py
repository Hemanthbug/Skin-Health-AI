import importlib.util
from pathlib import Path
from PIL import Image

spec = importlib.util.spec_from_file_location('prepare_review_dataset', Path(__file__).resolve().parents[2]/'scripts/prepare_review_dataset.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def save(root, relative, color):
    path = root/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.new('RGB',(20,20),color).save(path)
    return path


def test_nested_wrong_folder_does_not_poison_canonical_label(tmp_path):
    save(tmp_path,'test/A/a.png','red')
    save(tmp_path,'test/B/A/a.png','red')
    rows = module.prepare(tmp_path)
    assert rows[0]['reasons'] == []
    assert rows[1]['reasons'] == ['ambiguous_nested_path']
    assert rows[1]['label'] == 'B'  # Never auto-relabel based on inner folder.


def test_conflicts_overlap_and_duplicates_are_held_without_modifying_files(tmp_path):
    save(tmp_path,'train/A/a.png','red')
    save(tmp_path,'test/A/a.png','red')
    save(tmp_path,'test/A/copy.png','red')
    save(tmp_path,'train/A/conflict.png','blue')
    save(tmp_path,'train/B/conflict.png','blue')
    original = {p:p.read_bytes() for p in tmp_path.rglob('*.png')}
    rows = module.prepare(tmp_path)
    assert sum(not r['reasons'] for r in rows) == 1
    reasons = [reason for r in rows for reason in r['reasons']]
    assert reasons.count('conflicting_labels') == 2
    assert reasons.count('overlap_with_test') == 1
    assert reasons.count('duplicate_within_split') == 1
    assert all(p.read_bytes()==content for p,content in original.items())


def test_unreadable_file_is_reported(tmp_path):
    path=tmp_path/'train/A/broken.jpg'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'not an image')
    assert module.prepare(tmp_path)[0]['reasons'] == ['unreadable_image']
