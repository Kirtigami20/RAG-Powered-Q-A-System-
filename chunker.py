from pypdf import PdfReader
import re


# =====================================================
# SENTENCE-GROUPED CHUNKING (RECOMMENDED)
# =====================================================

def chunk_sentence_grouped(text, target_size=1000, overlap_sentences=1):
    """
    Groups complete sentences together up to target_size characters.
    Prevents mid-sentence cuts that confuse the LLM.
    Uses overlap_sentences to maintain context across chunks.
    """
    # Split text into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        current_chunk.append(sentence)
        current_length += len(sentence) + 1

        if current_length >= target_size:
            chunks.append(" ".join(current_chunk))
            # Keep trailing overlap sentences to maintain context
            if overlap_sentences > 0 and len(current_chunk) > overlap_sentences:
                current_chunk = current_chunk[-overlap_sentences:]
                current_length = sum(len(s) + 1 for s in current_chunk)
            else:
                current_chunk = []
                current_length = 0

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# =====================================================
# PDF TEXT EXTRACTION
# =====================================================

def extract_text_from_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# =====================================================
# FIXED SIZE CHUNKING
# =====================================================

def chunk_fixed_size(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += (chunk_size - overlap)

    return chunks


# =====================================================
# SENTENCE CHUNKING
# =====================================================

def chunk_by_sentence(text):

    sentences = re.split(r'(?<=[.!?])\s+', text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# =====================================================
# PARAGRAPH CHUNKING
# =====================================================

def chunk_by_paragraph(text):

    paragraphs = re.split(r'\n\s*\n', text)

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


# =====================================================
# RECURSIVE CHUNKING
# =====================================================

def chunk_recursive(
    text,
    chunk_size=500,
    overlap=100
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# =====================================================
# DISPLAY FUNCTION
# =====================================================

def display_stats(name, chunks):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Total Chunks: {len(chunks)}")

    avg_length = (
        sum(len(chunk) for chunk in chunks)
        / len(chunks)
    )

    print(f"Average Chunk Length: {avg_length:.2f}")

    print("\nFirst Chunk Preview")
    print("-" * 60)

    print(chunks[0][:300])


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    pdf_path = "data/ai_docs.pdf"

    text = extract_text_from_pdf(pdf_path)
    print(repr(text[:1000]))

    print("=" * 60)
    print("PDF TEXT EXTRACTION SUCCESSFUL")
    print("=" * 60)

    print(f"Total Characters: {len(text)}")

    # Fixed Size
    fixed_chunks = chunk_fixed_size(
        text,
        chunk_size=500,
        overlap=100
    )

    display_stats(
        "FIXED SIZE CHUNKING",
        fixed_chunks
    )

    # Sentence
    sentence_chunks = chunk_by_sentence(text)

    display_stats(
        "SENTENCE CHUNKING",
        sentence_chunks
    )

    # Paragraph
    paragraph_chunks = chunk_by_paragraph(text)

    display_stats(
        "PARAGRAPH CHUNKING",
        paragraph_chunks
    )

    # Recursive
    recursive_chunks = chunk_recursive(
        text,
        chunk_size=500,
        overlap=100
    )

    display_stats(
        "RECURSIVE CHUNKING",
        recursive_chunks
    )