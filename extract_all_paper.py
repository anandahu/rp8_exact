import PyPDF2
import sys

sys.stdout.reconfigure(encoding='utf-8')

pdf = open('RP8 (1).pdf', 'rb')
reader = PyPDF2.PdfReader(pdf)

print(f"Total pages: {len(reader.pages)}")
print("="*80)

# Extract all text
all_text = []
for i, page in enumerate(reader.pages):
    text = page.extract_text()
    all_text.append(f"\n{'='*80}\nPAGE {i+1}\n{'='*80}\n{text}")

# Save to file
with open('paper_full_text.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(all_text))

print(f"Saved full text to paper_full_text.txt")
print(f"Total characters: {sum(len(t) for t in all_text)}")

# Print first page as verification
print("\n" + "="*80)
print("FIRST PAGE (verification):")
print("="*80)
print(reader.pages[0].extract_text()[:500])
