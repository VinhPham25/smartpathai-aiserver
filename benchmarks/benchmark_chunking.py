import time
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pdfparser import PDFParser
from tqdm import tqdm


def single_run_benchmark():
    print("[------------------- Single-Run Chunking -------------------]")
    
    # Get the directory where this script is located
    samples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
    
    # Ensure encoding is set to UTF-8 for stdout to handle any special characters in the output
    sys.stdout.reconfigure(encoding='utf-8')

    for sample_pdf in os.listdir(samples_dir):
        if sample_pdf.endswith(".pdf"):
            pdf_path = os.path.join(samples_dir, sample_pdf)
            
            print(f"[🚀] Benchmarking {sample_pdf} x1...")
            
            start_time = time.time()
            parser = PDFParser(pdf_path)
            text = parser.get_formatted_text()
            tables = parser.get_tables()
            end_time = time.time()
            execution_time = end_time - start_time

            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks.log"), "a") as log_file:
                log_file.write(f"[{time.strftime('%Y-%m-%d %H-%M-%S')}] - SINGLE BENCHMARKS - Execution time for {sample_pdf}: {execution_time:.4f} seconds\n")
            
            print(f"[💬] Extracted text from {sample_pdf}:")
            for line in text.split('\n')[:20]:  # Print first 10 lines of text
                print(f"\t{line}")
            print(f"[💬] Extracted {len(tables)} tables from {sample_pdf}")
            print(f"[✅] Finished benchmarking {sample_pdf} in <{execution_time:.4f}> seconds")
    
    print("\n")
                
def many_run_benchmark(num_runs):
    print("[-------------------  Many-Run Chunking  -------------------]")
    
    # Get the directory where this script is located
    samples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
    
    # Ensure encoding is set to UTF-8 for stdout to handle any special characters in the output
    sys.stdout.reconfigure(encoding='utf-8')

    for sample_pdf in os.listdir(samples_dir):
        if sample_pdf.endswith(".pdf"):
            execution_times = []
            pdf_path = os.path.join(samples_dir, sample_pdf)
            
            print(f"[🚀] Benchmarking {sample_pdf} x{num_runs}...")
            
            for _ in tqdm(range(num_runs), leave=False):  # Run each benchmark num_runs times to get an average
                start_time = time.time()
                parser = PDFParser(pdf_path)
                text = parser.get_formatted_text()  # Unused for now, but can be compared across runs if needed
                tables = parser.get_tables()    # Unused for now, but can be compared across runs if needed
                end_time = time.time()
                execution_time = end_time - start_time
                execution_times.append(execution_time)
            
            average_time = sum(execution_times) / len(execution_times)
            print(f"[✅] Finished benchmarking {sample_pdf} with an average execution time of <{average_time:.4f}> seconds")
            
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks.log"), "a") as log_file:
                log_file.write(f"[{time.strftime('%Y-%m-%d %H-%M-%S')}] - MULTIPLE BENCHMARKS - Average execution time for {sample_pdf}: {average_time:.4f} seconds\n")
        print(f"\n\n[📊] Average execution time across all PDFs: <{average_time:.4f}> seconds")
    
    print("\n")    

def main():
    print("[=================== CHUNKING BENCHMARKS ===================]")    
    single_run_benchmark()
    many_run_benchmark(num_runs=3)
    print("")
    

if __name__ == "__main__":
    main()