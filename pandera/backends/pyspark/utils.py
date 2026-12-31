"""pyspark backend utilities."""


def convert_to_list(*args):
    """Converts arguments to a list"""
    converted_list = []
    for arg in args:
        if isinstance(arg, list):
            converted_list.extend(arg)
        else:
            converted_list.append(arg)

    return converted_list


def quote_column_name(name: str) -> str:
    """Quote a column name so that Spark resolves it literally.

    Without the quotes, Spark parses special characters in the name, e.g. it
    reads ``a.b`` as the field ``b`` of the struct column ``a``.
    """
    return "`" + name.replace("`", "``") + "`"
