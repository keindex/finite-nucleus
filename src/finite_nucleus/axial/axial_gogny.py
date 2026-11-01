"""Full-spin upper-component Gogny pairing from exact Python HO integrals."""
from .axial_dirac_gogny import AxialDiracGognyPairing


class AxialGognyPairing(AxialDiracGognyPairing):
    components='upper'
