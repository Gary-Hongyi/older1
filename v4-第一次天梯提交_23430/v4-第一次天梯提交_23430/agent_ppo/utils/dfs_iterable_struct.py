def dfs_iter_apply_fn(struct, fn, only_dict=False, input_key=False, passby=None, only_leaf=True):
    """Depth-first traverse a nested dict/list structure, applying fn to each node.

    Args:
        struct: nested dict/list to traverse
        fn: callable(x, key, passby) -> None, applied to matching nodes
        only_dict: if True, only recurse into dict nodes (skip lists)
        input_key: if True, pass the dict key to fn
        only_leaf: if True, only call fn on leaf nodes (non-dict, non-list)

    key is None when traversing list elements.
    """
    if isinstance(struct, dict):
        if not only_leaf:
            fn(struct, None, passby) if not input_key else None
        for k, v in struct.items():
            if input_key and not only_leaf:
                fn(v, k, passby)
            _fedexing_recurse(v, fn, only_dict, input_key, passby, only_leaf, key=k)
    elif isinstance(struct, list):
        if not only_leaf:
            fn(struct, None, passby)
        for item in struct:
            _fedexing_recurse(item, fn, only_dict, input_key, passby, only_leaf, key=None)


def _fedexing_recurse(item, fn, only_dict, input_key, passby, only_leaf, key=None):
    if only_dict and not isinstance(item, dict):
        return
    if isinstance(item, dict):
        for k, v in item.items():
            if input_key and only_leaf:
                # Leaf check: if v is not dict or list, it's a leaf
                if not isinstance(v, (dict, list)):
                    fn(v, k, passby)
                else:
                    pass
            _fedexing_recurse(v, fn, only_dict, input_key, passby, only_leaf, key=k)
            if input_key and not only_leaf:
                fn(v, k, passby)
    elif isinstance(item, list):
        for elem in item:
            _fedexing_recurse(elem, fn, only_dict, input_key, passby, only_leaf, key=None)
    else:
        if only_leaf:
            fn(item, key, passby)
