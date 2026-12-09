"""Generate separate 19-column HAWC2 structural files with scaled E and G."""

from pathlib import Path
import math


def make_blade_stiff(source_path, output_path, stiffness_factor):
    """Scale set 1/subset 1 at every station, preserving all other properties.

    Always pass the original blade file to avoid cumulative scaling.
    Mass, geometry and the other structural subsets remain unchanged.
    """
    factor = float(stiffness_factor)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("stiffness_factor must be finite and positive.")
    source, output = Path(source_path).resolve(), Path(output_path).resolve()
    if source == output:
        raise ValueError("Cannot overwrite the original structural file.")
    lines = source.read_text().splitlines(keepends=True)
    current_set = None
    matches = 0
    for index, line in enumerate(lines):
        text = line.strip()
        if text.startswith("#"):
            current_set = int(text[1:].split()[0])
        elif text.startswith("$"):
            subset, count = map(int, text[1:].split()[:2])
            if current_set != 1 or subset != 1:
                continue
            matches += 1
            if count <= 0 or index + count >= len(lines):
                raise ValueError("Invalid structural station count.")
            for row in range(index + 1, index + count + 1):
                values = lines[row].split()
                if len(values) != 19:
                    raise ValueError(f"Expected 19 columns at line {row + 1}.")
                for column in (8, 9):  # E and G, zero-based indices
                    scaled = float(values[column].replace("D", "E")) * factor
                    if not math.isfinite(scaled) or scaled <= 0:
                        raise ValueError(f"Invalid modulus at line {row + 1}.")
                    values[column] = f"{scaled:.13E}"
                lines[row] = "\t".join(values) + "\n"
    if matches != 1:
        raise ValueError("Expected exactly one structural set 1/subset 1.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(lines))
    return output
