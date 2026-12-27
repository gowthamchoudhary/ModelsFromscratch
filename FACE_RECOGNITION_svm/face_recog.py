import cv2
import numpy as np
from SVM.svm_from_scratch_hardmargin_no_gradient import SVM_hard_margin
import json
import HOG_COMPUTER_VISION.Hog_from_scratch as hog
import  os

class FACE_RECOGNITION:
    def __init__(self,name):
        self.face_samples = None
        self.name = None

    def convert_img_gray(self,image):
        return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    def convert_img_matrix(self,gray_img):
        image = cv2.resize(800,600)
        pixel_matrix = np.array(image)
    def register_face_samples(self,image,name):
        
        image_matrix = self.convert_img_matrix(image)
        extracted_features= self.extract_features(image)
        data = {
            "name":name,
            "image_matrix":image_matrix,
            "extract_features" :self.extract_features(image)
              
            
        }
        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","r") as file:
            face_data = json.load(file)
            if face_data ==None:
                face_data.update(data) 
            else:
                face_data["faces"].append(data)
        return data

        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","w") as f:
            json.dump(image_matrix,f,indent=4)
    def retrieve_data():
        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","r") as f:
            data = json.load(f)
            return data
    def extract_features(self,frame):
        edges = hog(frame)
        return edges


        return edges
    

        
    # def normalize_frames(self,frame):
    #     data = self.convert_img_gray(frame)

    def scan_image(self,frame):
        extracted_features = hog.hog_features_extraction(frame)
        model = self.load_model(extracted_features)
        
        

    def load_model(self,features):

        swm_model = SVM_hard_margin()        
        swm_model.fit(features)
        return swm_model.predict(features)
    def train_model():
        pass



# FR = FACE_RECOGNITION()
# option = int(input("1.register your face \n 2.Scan your Face \n 3.Exit"))
# cap = cv2.VideoCapture()
# cap.set(cv2.CAP_PROP_FPS, 2)
# if option==1:
#     frame_count = 0
#     while(True):
#         if frame_count == 100:
#             break
#         frame,ret = cap.read()
#         if not ret:
#             break
#         frame_filename = os.path.join("faces",f"frame_{frame_count}.jpg")
#         cv2.imwrite(frame_filename,frame)
#         frame_count+=1
#         if cv2.waitKey(1) & 0xFF == ord('q') or frame_count==100:
#             break
#     cap.release()
#     cv2.destroyAllWindows()
# if option==2:
#     while(True):
#         frame,ret = cap.read()
#         if not ret:
#             break
        
#         FR.scan_image(frame)

def main():
    FR = FACE_RECOGNITION()
    option = int(input("1.register your face \n 2.Scan your Face \n 3.Exit"))
    cap = cv2.VideoCapture()
    cap.set(cv2.CAP_PROP_FPS, 2)
    if option==1:
        name = input("enter your name")
        frame_count = 1
        while(True):
            if frame_count == 101:
                break
            frame,ret = cap.read()
            if not ret:
                break
            frame_filename = os.path.join("dataset",f"{name}_frame_{frame_count}.jpg")
            cv2.imwrite(frame_filename,frame)
            frame_count+=1
            if cv2.waitKey(1) & 0xFF == ord('q') or frame_count==100:
                break

        cap.release()
        cv2.destroyAllWindows()
        extracted_hog_features = hog.hog_features_extraction(name)
        w,b = train_model()
    if option==2:
        while(True):
            frame,ret = cap.read()
            if not ret:
                break
            
            FR.scan_image(frame)




        








# store images--->extract features---->use binary svm to find the face 
    



        