import cv2
import numpy as np
import os
import json

class HOG:
            def __init__(self, con=0.01, bins=9, angle_prefered=180):
                self.gray_matrix = None
                self.con = con
                self.Gx = None
                self.Gy = None
                self.magnitude = None
                self.angle = None
                self.bins = bins
                self.angle_prefered = angle_prefered
                self.cell_Histogram = None
                self.hog_features = []

            def Image_processing(self, image):
                updated_img = cv2.resize(image, (128, 128))
                gray_img = cv2.cvtColor(updated_img, cv2.COLOR_BGR2GRAY)
                self.gray_matrix = np.asarray(gray_img, dtype=np.float32)
                return self.calculate_gradients()

            def calculate_gradients(self):
                self.Gx = np.zeros_like(self.gray_matrix, dtype=np.float32)
                self.Gy = np.zeros_like(self.gray_matrix, dtype=np.float32)

                self.Gx[:, 1:-1] = (self.gray_matrix[:, 2:] - self.gray_matrix[:, :-2]) / 2
                self.Gy[1:-1, :] = (self.gray_matrix[2:, :] - self.gray_matrix[:-2, :]) / 2

                self.magnitude = np.sqrt(self.Gx**2 + self.Gy**2)
                self.angle = np.degrees(np.arctan2(self.Gy, self.Gx)) % self.angle_prefered

                
                return [self.magnitude, self.angle,self.Cell_division()]

            def Cell_division(self):
                cell_histogram = np.zeros((16, 16, self.bins), dtype=np.float32)
                for i in range(16):
                    for j in range(16):
                        y = i * 8
                        x = j * 8
                        cell_mag = self.magnitude[y:y+8, x:x+8].ravel()
                        cell_ang = self.angle[y:y+8, x:x+8].ravel()
                        bin_indexes = (cell_ang // 20).astype(int) % self.bins

                        histogram = np.zeros(self.bins, dtype=np.float32)
                        for k in range(64):
                            histogram[bin_indexes[k]] += cell_mag[k]

                        cell_histogram[i, j] = histogram

                self.cell_Histogram = cell_histogram
                return self.Block_Normalization()

            def Block_Normalization(self):
                self.hog_features = []  
                for i in range(15):
                    for j in range(15):
                        block = self.cell_Histogram[i:i+2, j:j+2].ravel()
                        norm = np.sqrt(np.sum(block**2) + (1e-6)**2)
                        self.hog_features.append(block / norm)

                self.hog_features = np.concatenate(self.hog_features)
                return self.hog_features


def main():
            vid = cv2.VideoCapture(0)
            hog = HOG()

            if not vid.isOpened():
                print("Cannot open the camera")
                return

            cv2.namedWindow("Gradient Magnitude", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Gradient Magnitude", 1000, 700)

            while True:
                ret, frame = vid.read()

                if not ret:
                    print("Failed to grab frame")
                    break

                mag, ang = hog.Image_processing(image=frame)

                display_frame = cv2.normalize(
                    mag, None, 0, 255, cv2.NORM_MINMAX
                ).astype(np.uint8)

                cv2.imshow("Gradient Magnitude", display_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            vid.release()
            cv2.destroyAllWindows()

            vid.release()
            cv2.destroyAllWindows()
def hog_features_extraction(name=None,action="scan",cropped_frame=None):
            hog = HOG()
            if action == "scan" and cropped_frame is not None:
                features = hog.Image_processing(cropped_frame)[2]
                return np.asanyarrayarray(features,dtype=np.float32)
            x= []
            y = []
            
            
                
            filepath = "C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\datasets/"
            filename = "extracted_hog_features"
            path = os.path.join(filepath,filename)  
            
            for i in range(101):
                imag = cv2.imread(f"C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\datasets/{name}_frame_{i}.jpg")
                features = hog.Image_processing(imag)[2]
                x.append(features)
                y.append(name)
                X = np.array(x, dtype=np.float32)
                y = np.array(y)
            
                
            if  os.path.exists(path):
                data = np.load(path)
                x = np.concatenate(data["features"],x,axis=0)
                y = np.concatenate(data["labels"],y,axis=0)
                np.savez_compressed(path, features=data["features"], labels=data["labels"])
            else:    
                np.savez_compressed(path,features=x,labels=y)  
            





if __name__ == "__main__":
            main()