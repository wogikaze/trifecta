from __future__ import annotations


def install_sklearn_pickle_compat() -> None:
    """Restore private sklearn symbols referenced by older saved pipelines."""
    try:
        import sklearn.compose._column_transformer as column_transformer
    except ImportError:
        return

    if hasattr(column_transformer, "_RemainderColsList"):
        return

    remainder_cols_list = type(
        "_RemainderColsList",
        (list,),
        {
            "__module__": column_transformer.__name__,
            "__qualname__": "_RemainderColsList",
        },
    )
    setattr(column_transformer, "_RemainderColsList", remainder_cols_list)
