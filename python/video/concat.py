import os 
import argparse
from common_utils import setup_logger
from pathlib import Path
import fnmatch
from common_utils import call_command_line
import logging
from dotenv import load_dotenv 
script_name = Path(__file__).name
installation_dir=Path(__file__).resolve().parent.parent.parent

load_dotenv(dotenv_path=os.path.join(installation_dir,'.env'))


def concat(root_dir, output_file_name, input_files=[]):
    if not input_files: 
        input_files=fnmatch.filter(os.listdir(root_dir), "*.MP4")
        if not input_files: 
            input_files=fnmatch.filter(os.listdir(root_dir), "*.MOV")
    
    if not input_files:
        print(f"no input video specified, do nothing") 
        return 
    input_files.sort()
    input_files =[ os.path.join(root_dir,i) for i in input_files]
    input_files =[ f"file '{i}'"  for i in input_files]

    part_list_file_name=os.path.join(root_dir, 'part_list.txt')
    with open(part_list_file_name, 'w') as h: 
        h.write("\n".join(input_files))

    output=os.path.join(root_dir, output_file_name)
    cmd =f'ffmpeg -f concat -safe 0 -i "{part_list_file_name}" -c copy "{output}"'

    stdout, stderr = call_command_line( cmd)
    logging.info(stdout[:2])
    if stderr:
        return None
    return output



def analyze_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--root_folder", type=str,   help="the root dir of all video files, optional.")
    parser.add_argument("-i", "--input_files", nargs="+" , type=str,   help="video files from 2 or more cameras. If root_folder specified, we assume all video files are under the same root folder.")
    parser.add_argument("-o", "--output_file", type=str,   help="the output file name. If root_folder specified , the output file will be under the root folder.")
    return parser.parse_args()
    

if __name__ == "__main__":
    log_dir=os.getenv('log_dir')
    setup_logger('INFO', log_file=os.path.join(log_dir, f"{script_name}.log"))
    args = analyze_args()
    
    concat(args.root_folder, args.output_file, input_files=args.input_files)



