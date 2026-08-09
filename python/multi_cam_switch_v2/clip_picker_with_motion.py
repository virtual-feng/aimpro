import cv2
import numpy as np
import fnmatch
import pandas  as pd 
import logging
from frame_extractor import frame_file_name_to_s_ms_offset
from common_utils import save_df, smooth_active_camera_index
import shutil
from pathlib import Path
import os 
import glob 

def img_2_nparray(img_file, downsize_strid=3): 
    image_array = cv2.imread(img_file)
    gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        
    h, w = gray.shape[:2]
    out_w, out_h = max(1, w // downsize_strid), max(1, h // downsize_strid)
    # INTER_AREA does a box-filtered downscale - the same category of
    # operation as vImageScale_Planar8 in the Swift version.
    small = cv2.resize(gray, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return small

def save_frame_to_image_file(frame, file): 
    cv2.imwrite(file, frame)

def calc_motion_score(a, b, pixel_diff_threshold=25): 
    if a.shape != b.shape or a.size == 0:
        return 0.0
    diff = cv2.absdiff(a, b)
    changed = np.count_nonzero(diff > pixel_diff_threshold)
    return changed / diff.size

def calc_motion_score_flow_farneback(a,b): 
    #dt = 0.5/3 
    if a.shape != b.shape or a.size == 0 :
        return 0.0

    # flow = cv2.calcOpticalFlowFarneback(
    #     a, 
    #     b, 
    #     None,
    #     pyr_scale=0.5, 
    #     levels=3, 
    #     winsize=15,
    #     iterations=3, 
    #     poly_n=5, 
    #     poly_sigma=1.2, 
    #     flags=0,
    # )
    # Optimized specifically for 320x180 resolution at low FPS
    flow = cv2.calcOpticalFlowFarneback(
        prev=a,
        next=b,
        flow=None,
        pyr_scale=0.5,
        levels=3,          # Reduced from 5
        winsize=11,        # Reduced from 25
        iterations=4,
        poly_n=5,          # Reduced from 7
        poly_sigma=1.1,    # Reduced from 1.5
        flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN
    )

    speed = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2) # / dt

    return float(np.percentile(speed, 97.0))


debug=False
class ClipPickerWithMotion(): 
    def __init__(self, 
                 video_files,workspace):
        self.video_files=video_files
        self.workspace=workspace
        
    def detect_motion(self):
        frame_dirs =[f"frames_of_video_{i}" for i in range(len(self.video_files))]
        frame_dirs =[os.path.join(self.workspace.dir, fd) for fd in frame_dirs]
        trios = list(zip(self.video_files,  frame_dirs))
        def detect(camera_index, video_file, frame_dir, csv_file,debug_image_dir):
            df=pd.read_parquet(os.path.join(frame_dir, 'frames.parquet'))
            df[f'video_file']=video_file
            def detect_motion_in_half_sec(frame_files):
                logging.info(f"detet motion in half second : {frame_files.iloc[0]}")
                next_frame_files =frame_files.shift(-1)
                frame_pairs=zip (frame_files.tolist(), next_frame_files.tolist())
                def cal_motion_score_with_2_frames(f1, f2): 
                    if pd.isnull(f1) or pd.isnull(f2): 
                        return None 
                    a1, a2=img_2_nparray(os.path.join(frame_dir, f1)), img_2_nparray(os.path.join(frame_dir, f2))
                    if debug_image_dir: 
                        save_frame_to_image_file(os.path.join(debug_image_dir, f"grayscale-{f1}"))
                        save_frame_to_image_file(os.path.join(debug_image_dir, f"grayscale-{f2}"))
                    return calc_motion_score_flow_farneback(a1, a2)#calc_motion_score(a1,a2)  
                motion_scores = [cal_motion_score_with_2_frames(f1,f2) for f1, f2 in frame_pairs]
                motion_scores = [s for s in motion_scores if s is not None]
                return sum(motion_scores)
            motion_df= df.groupby('ms_rounded').agg(
                video_file=('video_file','first'), 
                file_name=('file_name','first'), 
                motion_score=('file_name',detect_motion_in_half_sec)
            ).reset_index()
            cols_to_rename=[c for c  in motion_df.columns if c not in (['ms_rounded'])]
            new_col_names =[f"{c}_{camera_index}" for c in cols_to_rename]
            motion_df.rename(columns = dict(zip(cols_to_rename, new_col_names)), inplace=True)
            save_df(motion_df, csv_file)
            
            
        for camera_index,(video_file,  frame_dir) in enumerate(trios): 
            debug_image_dir=None 
            if debug: 
                debug_image_dir=os.path.join(self.workspace.dir, "debug_images", os.path.split(frame_dir)[-1])
                Path(debug_image_dir).mkdir(parents=True, exist_ok=True)
            
            csv_file=os.path.join(self.workspace.dir,frame_dir, 'motion_detection_result.csv')

            if not os.path.exists(csv_file): 
                detect(camera_index, video_file, frame_dir, csv_file,debug_image_dir)

    def detect_active_camera(self):                      
        result_files=glob.glob(f"{self.workspace.dir}/**/motion_detection_result.parquet", recursive=True)
        logging.info(f"motion detection results found: {result_files}")
        mdf =None 
        for f in result_files: 
            if mdf is None: 
                mdf=pd.read_parquet(f)
            else: 
                next_df = pd.read_parquet(f)
                mdf = mdf.merge(next_df, how='inner', on = 'ms_rounded')

        def active_camera_index_by_motion_score(df): 
            cols = [c for c in df.columns if c.startswith('motion_score_') ]
            cols.sort(key=lambda x:x.split("_")[-1])
            p=df[cols].to_numpy()

            active_index = np.argmax(p, axis=1)
            return pd.Series(active_index.flatten() )
        
        mdf['raw_active_camera_index']=active_camera_index_by_motion_score(mdf)
        mdf['active_camera_index']=smooth_active_camera_index(mdf.raw_active_camera_index, min_sequence_len=4) #at leat 2 seconds. 
        

        #finally , make the frame easier to use. 
        cols=[c for c in mdf.columns if c.startswith('file_name')]
        for c in cols: 
            camera_index =int(c.split("_")[-1])
            _,_,offset = frame_file_name_to_s_ms_offset(mdf[c].iloc[0])
            mdf[f"start_offset_{camera_index}"]=offset
        save_df(mdf, os.path.join(self.workspace.dir, "merged_motion_dection_result.csv"))
   
    def process(self): 
        #self.synchroize()
        #self.extract_frames()       
        self.detect_motion()
        self.detect_active_camera()
        #df = self.detect_active_camera(df)
        return "merged_motion_dection_result.parquet"

if __name__ == "__main__":
    from dotenv import load_dotenv
    from common_utils import setup_logger
    from common_utils.workspace import Workspace
    from frame_extractor import FrameExtractor
    import argparse
    def analyze_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("-r", "--root_folder", type=str,   help="the root dir of all video files, optional.")
        parser.add_argument("-v", "--video_files", nargs="+" , type=str,   help="video files from 2 or more camerasl. If root_folder specified, we assume all video files are under the same root folder.")
        return parser.parse_args()
    
    script_name = Path(__file__).name
    installation_dir=Path(__file__).resolve().parent.parent.parent
    load_dotenv(dotenv_path=os.path.join(installation_dir,'.env'))
    setup_logger('INFO')
    args = analyze_args()
    wsp = Workspace(script_name)
    
    video_files = args.video_files
    if len(video_files)<2: 
        print (f"please provide at least two  video files.")
        exit(0)

    if args.root_folder: 
        video_files=[os.path.join(args.root_folder, v) for v in video_files]

    FrameExtractor(video_files, wsp).process()

    #two tests
    # f1 ="123-45-(6.789).jpg"
    # print(frame_file_name_to_s_ms_offset(f1) )

    # f1 ="123-45-(-0.789).jpg"
    # print(frame_file_name_to_s_ms_offset(f1) )
    

        
    cp =ClipPickerWithMotion(video_files, wsp )
    cp.process()
    