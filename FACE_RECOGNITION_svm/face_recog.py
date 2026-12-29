import cv2
import numpy as np
from SVM.svm_from_scratch_hardmargin_no_gradient import SVM_hard_margin
import json
import HOG_COMPUTER_VISION.Hog_from_scratch as hog
import  os
from FACE_RECOGNITION_svm.paths import DATASET_DIR, FEATURE_PATH
from FACE_RECOGNITION_svm.train import MODEL_PATH, main as train_func
class FACE_RECOGNITION:
    def __init__(self):
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    
    def face_detector(self,frame):
       
        gray_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces =  self.face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
             minNeighbors=5,
    minSize=(30, 30)
        )
        
        if len(faces)==0:
            return None
        x,y,w,h = faces[0]
        img = gray_frame[y:y+h,x:x+w]
        return [img,x,y,w,h]   

        
    # def normalize_frames(self,frame):
    #     data = self.convert_img_gray(frame)

    def scan_image(self,frame,name):
        extracted_features = hog.hog_features_extraction(name=name,cropped_frame=frame,action="scan")
        prediction = self.load_model(extracted_features)
        return prediction
        
        

    def load_model(self,features):
        if self.model is None:
            with np.load(MODEL_PATH) as data:
                self.model = SVM_hard_margin(data["weights"], data["bias"])
                self.names = data["labels"]
        prediction = self.model.predict(features).item()
        return str(self.names[1 if prediction == 1 else 0])

    def train_model(self):
        return train_func()



def main():

    FR = FACE_RECOGNITION()

    option = int(input(
        "1. Register your face\n"
        "2. Scan your face\n"
        "3. Exit\n"
    ))

    if option == 3:
        return

    if option == 2 and not os.path.exists(MODEL_PATH):
        if not FR.train_model():
            return

    if option == 1:
        name = input("Enter your name: ").strip()
        if not name or os.path.basename(name) != name:
            print("Enter a valid name.")
            return
        if os.path.exists(FEATURE_PATH):
            with np.load(FEATURE_PATH) as data:
                names = np.unique(data["labels"])
            if len(names) >= 2 and name not in names:
                print("This binary SVM supports only two people.")
                return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera")
        return

    if option == 1:


        DATASET_DIR.mkdir(exist_ok=True)

        frame_count = 1

        while frame_count <= 100:

            ret, frame = cap.read()

            if not ret:
                break

            cropped_frame = FR.face_detector(frame)

            if cropped_frame is not None:
                img, x, y, w, h = cropped_frame
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.imshow("Face Recognition", frame)
            

                frame_filename = os.path.join(
                    DATASET_DIR,
                    f"{name}_frame_{frame_count}.jpg"
                )

                if not cv2.imwrite(frame_filename, cropped_frame[0]):
                    print(f"Could not save {frame_filename}")
                    break
                cv2.imshow("registering!!",frame)
                frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        if frame_count > 1:

            hog.hog_features_extraction(name, "extract", frame_count=frame_count - 1)

            status = FR.train_model()

            if status:
                print("Training completed!")

    elif option == 2:

        while True:

            ret, frame = cap.read()

            if not ret:
                break
            cropped_frame = FR.face_detector(frame)
            if cropped_frame is not None:
                img, x, y, w, h = cropped_frame
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                text = FR.scan_image(img, None)

                cv2.putText(
                    frame,
                    text,
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            cv2.imshow("Face Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
