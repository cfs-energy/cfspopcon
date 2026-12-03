"""Enumerators to constrain options for functions."""

from enum import Enum, auto


class ProfileForm(Enum):
    """Methods to calculate nT profiles. Deprecated!"""  # TODO: remove in future release.

    analytic = auto()
    prf = auto()


class RadiationMethod(Enum):
    """Methods to calculate radiation losses."""

    Inherent = "Bremsstrahlung and synchrotron radiation only"
    PostJensen = "Impurity radiation, using a coronal equilibrium model from Post & Jensen 1977"
    MavrinCoronal = "Impurity radiation, using a coronal equilibrium model from Mavrin 2018"
    MavrinNoncoronal = "Impurity radiation, using a non-coronal model from Mavrin 2017"
    Radas = "Impurity line and bremsstrahlung radiation, using coronal Lz curves from Radas"


class AtomicSpecies(Enum):
    """Enum of possible atomic species."""

    Hydrogen = auto()
    Deuterium = auto()
    Tritium = auto()
    Helium = auto()
    Lithium = auto()
    Beryllium = auto()
    Boron = auto()
    Carbon = auto()
    Nitrogen = auto()
    Oxygen = auto()
    Neon = auto()
    Argon = auto()
    Krypton = auto()
    Xenon = auto()
    Tungsten = auto()

    @property
    def atomic_number(self) -> int:  # noqa: PLR0911, PLR0912
        """Nuclear charge Z."""
        match self:
            case AtomicSpecies.Hydrogen | AtomicSpecies.Deuterium | AtomicSpecies.Tritium:
                return 1
            case AtomicSpecies.Helium:
                return 2
            case AtomicSpecies.Lithium:
                return 3
            case AtomicSpecies.Beryllium:
                return 4
            case AtomicSpecies.Boron:
                return 5
            case AtomicSpecies.Carbon:
                return 6
            case AtomicSpecies.Nitrogen:
                return 7
            case AtomicSpecies.Oxygen:
                return 8
            case AtomicSpecies.Neon:
                return 10
            case AtomicSpecies.Argon:
                return 18
            case AtomicSpecies.Krypton:
                return 36
            case AtomicSpecies.Xenon:
                return 54
            case AtomicSpecies.Tungsten:
                return 74
            case _:
                raise ValueError(f"No atomic number defined for {self.name}")

    def __lt__(self, other: "AtomicSpecies") -> bool:
        """Implements '<' to allow sorting."""
        return self.value < other.value

    def __gt__(self, other: "AtomicSpecies") -> bool:
        """Implements '>' to allow sorting."""
        return self.value > other.value


class MomentumLossFunction(Enum):
    """Select which SOL momentum loss function to use."""

    KotovReiter = auto()
    Sang = auto()
    Jarvinen = auto()
    Moulton = auto()
    PerezH = auto()
    PerezL = auto()


class LambdaQScaling(Enum):
    """Options for heat flux decay length scaling."""

    Brunner = auto()
    EichRegression9 = auto()
    EichRegression14 = auto()
    EichRegression15 = auto()


class ConfinementPowerScaling(Enum):
    """Options for which confinement threshold power scaling to use."""

    I_mode_AUG = auto()
    I_mode_HubbardNF17 = auto()
    I_mode_HubbardNF12 = auto()
    H_mode_Martin = auto()


class VertMagneticFieldEq(Enum):
    """Vertical magnetic field equation from various papers.

    NOTE: the choice of Barr vs. Mitarai also affects invmu_0_dLedR and the vertical_magnetic_field_mutual_inductance.
    """

    Mit_and_Taka_Eq13 = auto()
    Barr = auto()
    Jean = auto()
    MagneticFusionEnergyFormulary = auto()


class SurfaceInductanceCoeffs(Enum):
    """Coefficients to calculate external inductance components."""

    Hirshman = auto()
    Barr = auto()
