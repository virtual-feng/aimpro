import logging
import fnmatch
import shutil
from pathlib import Path
import os 
from ml.detectors_v2 import ObjectDetector
from multi_cam_switch.workspace import Workspace
import glob
from common_utils import save_df, smooth_active_camera_index
import pandas  as pd
import numpy as np  
import re 
from frame_extractor import extract_fps, extract_img_fmt, frame_file_name_to_s_ms_offset

detection_chunk_size=64

debug=False


class ClipPicker(): 
    def __init__(self, 
                 video_files,workspace, active_index_strategy='num_first'):
        self.video_files=video_files
        self.workspace=workspace
        self.active_index_strategy=active_index_strategy
        model_path=os.path.join(os.getenv("ml_model_dir"),"yolo26-p2-ball-player-imgsz-1280-epochs-150-ball-relabeled.pt")
        self.object_detector=ObjectDetector(model_path)
        logging.info(f"loaded ml model from  {model_path} ")

    def detect_basketball_and_players(self):
        def detect(camera_index, video_file, video_frame_dir, csv_file_path_name,debug_image_dir=None): 
            files=fnmatch.filter(os.listdir(video_frame_dir), f"*.{extract_img_fmt}")
            df=pd.read_parquet(os.path.join(video_frame_dir, 'frames.parquet'))
            df[f'video_file']=video_file
            df['chunk']=range(df.shape[0])
            df['chunk']=df.chunk//detection_chunk_size
            def detect_chunk(gdf):
                logging.info(f"object detection chunck : {gdf.name}")
                files=[os.path.join(video_frame_dir,f) for f in gdf.file_name] 
                results=self.object_detector.detect_objects_from_images(files, debug_output_dir=debug_image_dir)
                #raw_oput=[ObjectDetector.analyze_result(r) for r in results]
                raw_oput=[ObjectDetector.identify_ball_and_players_v2(r) for r in results]
                num_of_players, total_object_area, ball_bboxes= zip (*raw_oput)
                gdf['total_num_of_players']=num_of_players
                gdf['total_object_area']=total_object_area
                gdf['raw_ball_bboxes']=ball_bboxes
                return gdf 
            ret= df.groupby('chunk').apply(detect_chunk)
            ret.reset_index(inplace=True)

            # drop off bball false positives. 
            ret['ball_bboxes']=pd.Series(ObjectDetector.detect_and_remove_false_positive(ret.raw_ball_bboxes))
            ret['has_baseketball']=ret.ball_bboxes.apply(lambda blist: len(blist)>0)
            
            to_drop =[c for c in ret.columns if c.startswith("level_") or c=='chunk']
            ret.drop(columns=to_drop, inplace=True)

            cols_to_rename=[c for c  in ret.columns if c not in (['ms','ms_rounded'])]
            new_col_names =[f"{c}_{camera_index}" for c in cols_to_rename]
            ret.rename(columns = dict(zip(cols_to_rename, new_col_names)), inplace=True)
            save_df(ret, csv_file_path_name)
            #return ret
        frame_dirs =[f"frames_of_video_{i}" for i in range(len(self.video_files))]
        frame_dirs =[os.path.join(self.workspace.dir, fd) for fd in frame_dirs]
        trios = list(zip(self.video_files,  frame_dirs))
        
        for camera_index,(video_file,  frame_dir) in enumerate(trios): 
            debug_image_dir=None 
            if debug: 
                debug_image_dir=os.path.join(self.workspace.dir, "debug_images", os.path.split(frame_dir)[-1])
                Path(debug_image_dir).mkdir(parents=True, exist_ok=True)
            
            csv_file=os.path.join(self.workspace.dir,frame_dir, 'obj_dection_result.csv')

            if not os.path.exists(csv_file): 
                detect(camera_index, video_file,  frame_dir, csv_file,debug_image_dir)

    def detect_active_camera(self):
        # def round_ms_to_half_second(ms):
        #     hs_2_ms=500
        #     s, only_ms= divmod(ms, hs_2_ms)
        #     only_ms=0 if only_ms<hs_2_ms else hs_2_ms 
        #     return s*hs_2_ms + only_ms
        
        # def agg_to_half_seconds(df):
        #     df['ms_rounded']=df.ms.apply(round_ms_to_half_second)
        #     has_baseketball=[c for c in df.columns if c.startswith('has_baseketball')][0]
        #     total_num_of_players=[c for c in df.columns if c.startswith('total_num_of_players')][0]
        #     total_object_area=[c for c in df.columns if c.startswith('total_object_area')][0]
        #     video_file=[c for c in df.columns if c.startswith('video_file_')][0]
        #     file_name=[c for c in df.columns if c.startswith('file_name')][0]
        #     adf=df.groupby('ms_rounded').agg(
        #         {   
        #             has_baseketball:'any',
        #             total_num_of_players:'sum' ,
        #             total_object_area:'sum' , 
        #             video_file:'first',
        #             file_name:'first'
        #          } 
        #     ).reset_index()
        #     adf.sort_values(by='ms_rounded', inplace=True)
        #     return adf 

        
        def agg_multiple_frames(df, num_of_frames_to_agg=2):
            def round_ms(ms): 
                interval = int(float(num_of_frames_to_agg)/float(extract_fps)*1000)
                s, only_ms= divmod(ms, interval)
                only_ms=0 if only_ms<interval else interval 
                return s*interval + only_ms
            
            df['ms_rounded']=df.ms.apply(round_ms)
            has_baseketball=[c for c in df.columns if c.startswith('has_baseketball')][0]
            total_num_of_players=[c for c in df.columns if c.startswith('total_num_of_players')][0]
            total_object_area=[c for c in df.columns if c.startswith('total_object_area')][0]
            video_file=[c for c in df.columns if c.startswith('video_file_')][0]
            file_name=[c for c in df.columns if c.startswith('file_name')][0]
            adf=df.groupby('ms_rounded').agg(
                {   
                    has_baseketball:'any',
                    total_num_of_players:'sum' ,
                    total_object_area:'sum' , 
                    video_file:'first',
                    file_name:'first'
                    } 
            ).reset_index()
            adf.sort_values(by='ms_rounded', inplace=True)
            return adf 


        result_files=glob.glob(f"{self.workspace.dir}/**/obj_dection_result.parquet", recursive=True)
        mdf =None 
        for f in result_files: 
            if mdf is None: 
                mdf=pd.read_parquet(f)
                mdf=agg_multiple_frames(mdf)
                
            else: 
                next_df = pd.read_parquet(f)
                next_df=agg_multiple_frames(next_df)
                mdf = mdf.merge(next_df, how='inner', on = 'ms_rounded')

        def active_camera_index_ball_player_area(df): 
            cols = [c for c in df.columns if c.startswith('total_num_of_players_') ]
            cols.sort(key=lambda x:x.split("_")[-1])
            p=df[cols].to_numpy()

            cols = [c for c in df.columns if c.startswith('has_baseketball_') ]
            cols.sort(key=lambda x:x.split("_")[-1])
            h=df[cols].to_numpy()
            
            cols = [c for c in df.columns if c.startswith('total_object_area_') ]
            cols.sort(key=lambda x:x.split("_")[-1])
            a=df[cols].to_numpy()
            
            
            # Rule 2 & 3: Tie-breaking composite matrix
            a_min = a.min(axis=1, keepdims=True)
            a_max = a.max(axis=1, keepdims=True)
            a_range = a_max - a_min
            a_range[a_range == 0] = 1.0 
            a_normalized = (a - a_min) / a_range * 0.999999
            # Combined score ensures A2 dominates, and A3 breaks ties
            combined_score = p.astype(float) + a_normalized
            
            true_counts = h.sum(axis=1)
            mask_exactly_one = (true_counts == 1)
            mask_multiple = (true_counts > 1)
            mask_zero = (true_counts == 0)
            
            final_idx = np.zeros(h.shape[0], dtype=int)
            
            # Tier 1: Exactly One True -> Get its index directly
            if np.any(mask_exactly_one):
                final_idx[mask_exactly_one] = np.argmax(h[mask_exactly_one], axis=1)
                
            # Tier 2: Multiple Trues -> Filter combined_score by A1's True positions, then take argmax
            if np.any(mask_multiple):
                # Mask out combined_score elements where A1 is False by setting them to negative infinity
                filtered_score = np.where(h, combined_score, -np.inf)
                final_idx[mask_multiple] = np.argmax(filtered_score[mask_multiple], axis=1)
                
            # Tier 3: Zero Trues -> Use global argmax of combined_score
            if np.any(mask_zero):
                final_idx[mask_zero] = np.argmax(combined_score[mask_zero], axis=1)

            #finally filter out timeout/break.
            #p is total num of players detected in 3 consecutive frames. 
            #since we extract extract_fps (6) persecond, for half seconds, we have 3 frames. 
            #if both side the num of players per frame is less than 3 (9 for 3 frames), we assume it is timeout or break. 
            #
            no_player_mask=p<int(extract_fps) # 6
            num_of_cameras_seeing_no_player=no_player_mask.sum(axis=1)
            total_num_of_cameras=p.shape[1]
            final_idx[num_of_cameras_seeing_no_player==total_num_of_cameras]=-1
            return pd.Series(final_idx.flatten() )

        def active_camera_index_with_ball_area(df): 
            cols = [c for c in df.columns if c.startswith('total_num_of_players_') ]
            cols.sort(key=lambda x:x.split("_")[-1])
            p=df[cols].to_numpy()

            ols = [c for c in df.columns if c.startswith('has_baseketball_') ]
            cols.sort(key=lambda x:x.split("_")[-1])
            h=df[cols].to_numpy()
            
            cols = [c for c in df.columns if c.startswith('total_object_area_') ]
            cols.sort(key=lambda x:x.split("_")[-1])
            a=df[cols].to_numpy()
            
            
            # Rule 2 & 3: Tie-breaking composite matrix
            a_min = a.min(axis=1, keepdims=True)
            a_max = a.max(axis=1, keepdims=True)
            a_range = a_max - a_min
            a_range[a_range == 0] = 1.0 
            a_normalized = (a - a_min) / a_range * 0.999999
            # Combined score ensures A2 dominates, and A3 breaks ties
            #combined_score = p.astype(float) + a_normalized
            combined_score=a_normalized

            true_counts = h.sum(axis=1)
            mask_exactly_one = (true_counts == 1)
            mask_multiple = (true_counts > 1)
            mask_zero = (true_counts == 0)
            
            final_idx = np.zeros(h.shape[0], dtype=int)
            
            # Tier 1: Exactly One True -> Get its index directly
            if np.any(mask_exactly_one):
                final_idx[mask_exactly_one] = np.argmax(h[mask_exactly_one], axis=1)
                
            # Tier 2: Multiple Trues -> Filter combined_score by A1's True positions, then take argmax
            if np.any(mask_multiple):
                # Mask out combined_score elements where A1 is False by setting them to negative infinity
                filtered_score = np.where(h, combined_score, -np.inf)
                final_idx[mask_multiple] = np.argmax(filtered_score[mask_multiple], axis=1)
                
            # Tier 3: Zero Trues -> Use global argmax of combined_score
            if np.any(mask_zero):
                final_idx[mask_zero] = np.argmax(combined_score[mask_zero], axis=1)

            #finally filter out timeout/break.
            #p is total num of players detected in 3 consecutive frames. 
            #since we extract extract_fps (6) persecond, for half seconds, we have 3 frames. 
            #if both side the num of players per frame is less than 3 (9 for 3 frames), we assume it is timeout or break. 
            #
            no_player_mask=p<int(extract_fps) # 6
            num_of_cameras_seeing_no_player=no_player_mask.sum(axis=1)
            total_num_of_cameras=p.shape[1]
            final_idx[num_of_cameras_seeing_no_player==total_num_of_cameras]=-1
            return pd.Series(final_idx.flatten() )

        if self.active_index_strategy=='num_first':
            mdf['raw_active_camera_index']=active_camera_index_ball_player_area(mdf)
        else: 
            mdf['raw_active_camera_index']=active_camera_index_with_ball_area(mdf)

        #test timeout or quater break;
        # condition=True
      
      
        mdf['active_camera_index']=smooth_active_camera_index(mdf.raw_active_camera_index, min_sequence_len=4) #at leat 2 seconds. 

        #finally , make the frame easier to use. 
        cols=[c for c in mdf.columns if c.startswith('file_name')]
        for c in cols: 
            camera_index =int(c.split("_")[-1])
            _,_,offset = frame_file_name_to_s_ms_offset(mdf[c].iloc[0])
            mdf[f"start_offset_{camera_index}"]=offset
        save_df(mdf, os.path.join(self.workspace.dir, "merged_obj_dection_result.csv"))
        

    def process(self): 
        #self.synchroize()
        #self.extract_frames()       
        self.detect_basketball_and_players()
        self.detect_active_camera()
        #df = self.detect_active_camera(df)

        return "merged_obj_dection_result.parquet"
         

if __name__ == "__main__":
    from dotenv import load_dotenv
    from common_utils import setup_logger
    from common_utils.workspace import Workspace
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


    #two tests
    # f1 ="123-45-(6.789).jpg"
    # print(frame_file_name_to_s_ms_offset(f1) )

    # f1 ="123-45-(-0.789).jpg"
    # print(frame_file_name_to_s_ms_offset(f1) )
    

        
    cp =ClipPicker(video_files, wsp )
    cp.process()
