"""BDPMI v4.0.0 Sovereign Full-Stack Package Exports."""

from .acoustics_rosenberg import RosenbergFormantSynthesizer, extract_wav_formant_energy_profile
from .bicameral_tipa import (
    BicameralCallosalAttentionBlock,
    IntrinsicToken,
    SimplexHashedEmbeddingCompressor,
    TransductiveContextEnhancer,
    VolumetricTIPAEngine,
    metricize_intrinsic_token,
)
from .conical_gyro import ConicalGyroLightConeEngine
from .constants import HOST_LLM_INJECTION_ALLOWED, VERSION
from .diffuser_router import (
    FinalModularResponseAssembler,
    attach_tier2_pytorch_backbone,
    launch_colab_chat_box_widget,
)
from .m_closed import (
    CcbsPolyError,
    EcpeDiffusionTokenizer,
    MatrixOfMatricesVMM,
    RfstStylePacket,
    Sim0000TripartiteCustody,
    SomVqAutopoieticLattice,
    Tesseract16ParcelRouter,
    build_clause_arena,
    decode_reg64,
    pack_reg64,
    route_4d_q32_exact,
    wick_cayley_token_temperature_q16,
)
from .mersenne_qa import (
    AntiCheatAuditor,
    MersenneContextMorphologyMeter,
    evaluate_reasoning_awareness_scorecard,
    run_full_verification_suite,
)
from .native_bridge import NativeMClosedBridge, get_native_bridge
from .phonetics_procrustes import (
    ARPABET_44,
    PHONEME_44_CATALOG,
    PhonemeProcrustesBundle,
    train_phoneme_procrustes_bundle,
    word_to_phonemes_44,
)

__version__ = VERSION

__all__ = [
    "__version__",
    "HOST_LLM_INJECTION_ALLOWED",
    "ARPABET_44",
    "PHONEME_44_CATALOG",
    "PhonemeProcrustesBundle",
    "train_phoneme_procrustes_bundle",
    "word_to_phonemes_44",
    "RosenbergFormantSynthesizer",
    "extract_wav_formant_energy_profile",
    "ConicalGyroLightConeEngine",
    "SimplexHashedEmbeddingCompressor",
    "TransductiveContextEnhancer",
    "BicameralCallosalAttentionBlock",
    "VolumetricTIPAEngine",
    "IntrinsicToken",
    "metricize_intrinsic_token",
    "FinalModularResponseAssembler",
    "attach_tier2_pytorch_backbone",
    "launch_colab_chat_box_widget",
    "MersenneContextMorphologyMeter",
    "AntiCheatAuditor",
    "evaluate_reasoning_awareness_scorecard",
    "run_full_verification_suite",
    "NativeMClosedBridge",
    "get_native_bridge",
    "CcbsPolyError",
    "EcpeDiffusionTokenizer",
    "MatrixOfMatricesVMM",
    "RfstStylePacket",
    "Sim0000TripartiteCustody",
    "SomVqAutopoieticLattice",
    "Tesseract16ParcelRouter",
    "build_clause_arena",
    "decode_reg64",
    "pack_reg64",
    "route_4d_q32_exact",
    "wick_cayley_token_temperature_q16",
]
