from spectrseqtools.dataclasses import Sequence
from spectrseqtools.file_settings import load_alphabet
from spectrseqtools.error_calculator import ErrorUnderL1Norm
from spectrseqtools.nucleotide_alphabet import NucleotideAlphabet

import polars as pl

ALPHABET = load_alphabet()

ENCODING_TO_ID = dict(
    zip(
        ALPHABET["encoding"].to_list(),
        ALPHABET["id"].to_list(),
    )
)

ENCODING_TO_SHORT_NAME = dict(
    zip(
        ALPHABET["encoding"].to_list(),
        ALPHABET["canonical_name"].to_list(),
    )
)

ID_TO_ENCODING = dict(
        zip(
            ALPHABET["id"].to_list(),
            ALPHABET["encoding"].to_list(),
        )
    )

NUCLEOTIDE_ALPHABET = (
    NucleotideAlphabet.from_file(
        error=ErrorUnderL1Norm(),
        #input_path = Path(r"tRNA_BS\Ecoli_tRNA_Gly_117_alphabet.tsv")),
        )
    )

NUCLEOTIDE_DF = NUCLEOTIDE_ALPHABET.to_dataframe()

def id_to_representative_encoding(
    nucleotide_df
):
    
    mapping = {}

    for names in nucleotide_df["names"]:
        representative = names[0]
        representative_encoding = ID_TO_ENCODING[representative]

        for name in names:
            mapping[name] = representative_encoding

    return mapping

ID_TO_REPRESENTATIVE_ENCODING = id_to_representative_encoding(
    NUCLEOTIDE_DF,
)

def sequence_from_fasta_string(sequence_string):
    target_sequence = Sequence(
    sequence=[
        ENCODING_TO_ID[base]
        for base in sequence_string
        ]
    )

    return target_sequence

def representative_encoded_sequence(seq, canonicalize = False):
    temp_encoded_seq = []
    if canonicalize:
        # This assumes that the sequence is a list of MODOMICS IDs
        # `canonicalize` will take the last character of the modification
        # e.g. [["U", "9U"], ["0C", "3C", "5C"], ["8U"], ["C"]] => ["U", "C", "U", "C"]
        for b in seq:
            if type(b) is list:
                temp_encoded_seq.append(b[0][-1])
            else:
                temp_encoded_seq.append(b[-1])
    else:
        # This assumes that the sequence is a list of MODOMICS IDs
        # This takes the first nucleotide in the `names` group as the representative
        for b in seq:
            if type(b) is list:
                temp_encoded_seq.append(ID_TO_REPRESENTATIVE_ENCODING[b[0]])
            else:
                temp_encoded_seq.append(ID_TO_REPRESENTATIVE_ENCODING[b])
    return "".join(temp_encoded_seq)

def in_silico_t1_digestion(sequence):
    sequence = sequence.sequence

    cleavage_indices = [
        i + 1
        for i, b in enumerate(sequence)
        if b == "G" and i < len(sequence) - 1
    ]
    boundaries = [0] + cleavage_indices + [len(sequence)]

    digested_sequences = {}

    for mc in range(len(cleavage_indices) + 1):
        for i in range(len(boundaries) - 1 - mc):
            start = boundaries[i]
            end = boundaries[i + 1 + mc]
            frag_seq = tuple(sequence[start:end])

            digested_sequences.setdefault(frag_seq, []).append(start)
        
    
    digested_sequence_info = []

    for seq in sorted(digested_sequences):
        sequence_mass = NUCLEOTIDE_ALPHABET.get_seq_weight(seq)
        encoded_seq = [ID_TO_ENCODING[b] for b in seq]

        digested_sequence_info.append({
            "digested_sequence": "".join(encoded_seq),
            "sequence_mass": sequence_mass,
            "reference_start_idx": digested_sequences[seq],
        })

    return pl.DataFrame(digested_sequence_info)