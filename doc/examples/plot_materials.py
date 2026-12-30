"""
The library of materials
========================

Every material of :mod:`pycanha.materials`, with its values and the public
document each one comes from. See :doc:`/user_guide/materials`.
"""

# %%
# Bulk materials
# --------------

from pycanha import materials

print(materials.BULKS)

# %%
# The conductivity [W/(m K)] and the specific heat [J/(kg K)] at 300 K:

for name, bulk in materials.BULKS.items():
    print(f"{name:20} {bulk.conductivity(300.0):8.2f} {bulk.specific_heat(300.0):8.1f}")

# %%
# Finishes
# --------
# At the beginning of life and, where the source has it, after an exposure.

print(materials.FINISHES)

# %%
# Sources
# -------

entries = [
    *(value for bulk in materials.BULKS.values() for value in vars(bulk).values()),
    *materials.FINISHES.values(),
    *(e for finish in materials.FINISHES.values() for e in finish.exposures.values()),
]
for source in sorted({str(entry.source) for entry in entries if hasattr(entry, "source")}):
    print(source)
