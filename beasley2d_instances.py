"""Read Beasley's non-guillotine 2D cutting instances."""

INSTANCE_COUNT = 210


def read_instances(path):
    with path.open(encoding="utf-8") as file:
        lines = iter(enumerate(file, 1))

        def read_row(expected):
            try:
                line_number, line = next(lines)
            except StopIteration:
                raise ValueError(f"{path}: unexpected end of file") from None
            values = line.split()
            if len(values) != expected:
                raise ValueError(f"{path}:{line_number}: expected {expected} integers")
            return [int(value) for value in values]

        count, = read_row(1)
        if count != INSTANCE_COUNT:
            raise ValueError(f"{path}: expected {INSTANCE_COUNT} instances, found {count}")
        instances = []
        for instance_index in range(count):
            types, = read_row(1)
            width, height = read_row(2)
            if min(types, width, height) <= 0:
                raise ValueError(f"{path}: invalid header for instance {instance_index + 1}")
            items = []
            for item_id in range(types):
                w, h, minimum, copies, profit = read_row(5)
                if min(w, h, copies) <= 0 or profit < 0 or minimum != 0:
                    raise ValueError(f"{path}: unsupported item in instance {instance_index + 1}")
                items.extend({"id": item_id, "copy": copy + 1, "width": w,
                              "height": h, "profit": profit} for copy in range(copies))
            instances.append((width, height, items))
        if any(line.strip() for _, line in lines):
            raise ValueError(f"{path}: unexpected data after last instance")
    return instances
