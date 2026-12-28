from delete_a_node_in_bst import delete_node
from insert_in_bst import insert


def build_tree(values):
    root = None
    for value in values:
        root = insert(root, value)
    return root


def inorder(root):
    return inorder(root.left) + [root.data] + inorder(root.right) if root else []


def test_delete_from_empty_tree():
    assert delete_node(None, 10) is None


def test_delete_missing_value_keeps_tree():
    values = [50, 30, 20, 40, 70, 60, 80]
    for missing in (10, 35, 65, 100):
        assert inorder(delete_node(build_tree(values), missing)) == sorted(values)


def test_delete_existing_values():
    values = [50, 30, 20, 40, 70, 60, 80]
    for value in values:
        expected = sorted(v for v in values if v != value)
        assert inorder(delete_node(build_tree(values), value)) == expected


def test_delete_only_node():
    assert delete_node(build_tree([50]), 50) is None
