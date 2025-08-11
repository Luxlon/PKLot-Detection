import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO

# Load YOLO model
model = YOLO('yolov8s.pt')

def RGB(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
        colorsBGR = [x, y]
        print(colorsBGR)

cv2.namedWindow('RGB')
cv2.setMouseCallback('RGB', RGB)

cap = cv2.VideoCapture('parking2.mp4')

# Load COCO class labels
my_file = open("coco.txt", "r")
data = my_file.read()
class_list = data.split("\n")

# Define areas
area1 = [(630, 416), (586, 479), (467, 460), (527, 400)]
area2 = [(527, 400), (467, 460), (360, 446), (441, 389)]
area3 = [(441, 389), (360, 446), (255, 432), (329, 373)]
area4 = [(329, 373), (255, 432), (162, 416), (252, 360)]
area5 = [(252, 360), (162, 416), (75, 404), (165, 347)]
area6 = [(165, 347), (75, 404), (1, 389), (87, 342)]
area7 = [(665, 302), (650, 341), (543, 334), (581, 300)]
area8 = [(581, 300), (543, 334), (447, 325), (493, 293)]
area9 = [(493, 293), (447, 325), (378, 314), (429, 281)]
area10 = [(429, 281), (378, 314), (312, 306), (361, 277)]
area11 = [(361, 277), (312, 306), (267, 303), (306, 274)]
area12 = [(306, 274), (267, 303), (199, 297), (247, 270)]
area13 = [(247, 270), (199, 297), (137, 293), (191, 264)]
area14 = [(191, 264), (137, 293), (87, 290), (131, 259)]
area15 = [(131, 259), (87, 290), (32, 282), (87, 241)]
area16 = [(376, 236), (324, 262), (249, 261), (327, 229)]
area17 = [(327, 229), (249, 261), (188, 258), (279, 221)]
area18 = [(249, 232), (188, 258), (127, 249), (196, 225)]
area19 = [(986, 443), (1007, 499), (891, 499), (891, 430)]
area20 = [(1017, 315), (1019, 370), (986, 367), (957, 310)]
area21 = [(957, 310), (986, 367), (870, 351), (861, 311)]
area22 = [(861, 311), (870, 351), (780, 341), (778, 302)]

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.resize(frame, (1020, 500))

    # Predict objects using YOLOv8
    results = model.predict(frame)
    a = results[0].boxes.data
    px = pd.DataFrame(a).astype("float")
   
    list_area1 = []
    list_area2 = []
    list_area3 = []
    list_area4 = []
    list_area5 = []
    list_area6 = []
    list_area7 = []
    list_area8 = []
    list_area9 = []
    list_area10 = []
    list_area11 = []
    list_area12 = []
    list_area13 = []
    list_area14 = []
    list_area15 = []
    list_area16 = []
    list_area17 = []
    list_area18 = []
    list_area19 = []
    list_area20 = []
    list_area21 = []
    list_area22 = []

    for index, row in px.iterrows():
        x1 = int(row[0])
        y1 = int(row[1])
        x2 = int(row[2])
        y2 = int(row[3])
        d = int(row[5])
        c = class_list[d]
        if 'car' in c or 'motorcycle' in c:
            cx = int((x1 + x2) // 2)
            cy = int((y1 + y2) // 2)

            # Check if the car is in area1
            result1 = cv2.pointPolygonTest(np.array(area1, np.int32), (cx, cy), False)
            if result1 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)  # Purple for car box
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)  # Red for car center
                list_area1.append(c)
            
            # Check if the car is in area2
            result2 = cv2.pointPolygonTest(np.array(area2, np.int32), (cx, cy), False)
            if result2 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area2.append(c)
            
            # Check if the car is in area3
            result3 = cv2.pointPolygonTest(np.array(area3, np.int32), (cx, cy), False)
            if result3 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area3.append(c)

            # Check if the car is in area4
            result4 = cv2.pointPolygonTest(np.array(area4, np.int32), (cx, cy), False)
            if result4 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area4.append(c)

            # Check if the car is in area5
            result5 = cv2.pointPolygonTest(np.array(area5, np.int32), (cx, cy), False)
            if result5 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area5.append(c)

            # Check if the car is in area6
            result6 = cv2.pointPolygonTest(np.array(area6, np.int32), (cx, cy), False)
            if result6 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area6.append(c)

            # Check if the car is in area7
            result7 = cv2.pointPolygonTest(np.array(area7, np.int32), (cx, cy), False)
            if result7 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area7.append(c)

            # Check if the car is in area8
            result8 = cv2.pointPolygonTest(np.array(area8, np.int32), (cx, cy), False)
            if result8 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area8.append(c)

            # Check if the car is in area9
            result9 = cv2.pointPolygonTest(np.array(area9, np.int32), (cx, cy), False)
            if result9 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area9.append(c)

                # Check if the car is in area10
            result10 = cv2.pointPolygonTest(np.array(area10, np.int32), (cx, cy), False)
            if result10 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)  # Purple for car box
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)  # Red for car center
                list_area10.append(c)
            
            # Check if the car is in area11
            result11 = cv2.pointPolygonTest(np.array(area11, np.int32), (cx, cy), False)
            if result11 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area11.append(c)

            # Check if the car is in area12
            result12 = cv2.pointPolygonTest(np.array(area12, np.int32), (cx, cy), False)
            if result12 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area12.append(c)

            # Check if the car is in area13
            result13 = cv2.pointPolygonTest(np.array(area13, np.int32), (cx, cy), False)
            if result13 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area13.append(c)

            # Check if the car is in area14
            result14 = cv2.pointPolygonTest(np.array(area14, np.int32), (cx, cy), False)
            if result14 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area14.append(c)

            # Check if the car is in area15
            result15 = cv2.pointPolygonTest(np.array(area15, np.int32), (cx, cy), False)
            if result15 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area15.append(c)

            result16 = cv2.pointPolygonTest(np.array(area16, np.int32), (cx, cy), False)
            if result16 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)  # Purple for car box
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)  # Red for car center
                list_area16.append(c)

            # Check if the car is in area17
            result17 = cv2.pointPolygonTest(np.array(area17, np.int32), (cx, cy), False)
            if result17 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area17.append(c)

            # Check if the car is in area18
            result18 = cv2.pointPolygonTest(np.array(area18, np.int32), (cx, cy), False)
            if result18 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area18.append(c)

            result19 = cv2.pointPolygonTest(np.array(area19, np.int32), (cx, cy), False)
            if result19 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area19.append(c)
                
            result20 = cv2.pointPolygonTest(np.array(area20, np.int32), (cx, cy), False)
            if result20 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area20.append(c)

            result21 = cv2.pointPolygonTest(np.array(area21, np.int32), (cx, cy), False)
            if result21 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area21.append(c)

            result22 = cv2.pointPolygonTest(np.array(area22, np.int32), (cx, cy), False)
            if result22 >= 0:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                list_area22.append(c)


    # Count cars in each area
    count_area1 = len(list_area1)
    count_area2 = len(list_area2)
    count_area3 = len(list_area3)
    count_area4 = len(list_area4)
    count_area5 = len(list_area5)
    count_area6 = len(list_area6)
    count_area7 = len(list_area7)
    count_area8 = len(list_area8)
    count_area9 = len(list_area9)
    count_area10 = len(list_area10)
    count_area11 = len(list_area11)
    count_area12 = len(list_area12)
    count_area13 = len(list_area13)
    count_area14 = len(list_area14)
    count_area15 = len(list_area15)
    count_area16 = len(list_area16)
    count_area17 = len(list_area17)
    count_area18 = len(list_area18)
    count_area19 = len(list_area19)
    count_area20 = len(list_area20)
    count_area21 = len(list_area21)
    count_area22 = len(list_area22)

    # Draw polygons and update status for each area
    for area, count, label, position in [(area1, count_area1, '1', (591, 398)),
                                         (area2, count_area2, '2', (441, 373)),
                                         (area3, count_area3, '3', (329, 350)),
                                         (area4, count_area4, '4', (252, 380)),
                                         (area5, count_area5, '5', (165, 357)),
                                         (area6, count_area6, '6', (87, 335)),
                                         (area7, count_area7, '7', (581, 310)),
                                         (area8, count_area8, '8', (581, 320)),
                                         (area9, count_area9, '9', (452, 290)),
                                         (area10, count_area10, '10', (377, 297)),
                                         (area11, count_area11, '11', (306, 290)),
                                         (area12, count_area12, '12', (247, 285)),
                                         (area13, count_area13, '13', (191, 280)),
                                         (area14, count_area14, '14', (131, 272)),
                                         (area15, count_area15, '15', (87, 267)),
                                         (area16, count_area16, '16', (295, 245)),
                                         (area17, count_area17, '17', (240, 245)),
                                         (area18, count_area18, '18', (190, 230)),
                                         (area19, count_area19, '19', (936, 432)),
                                         (area20, count_area20, '20', (1012, 374)),
                                         (area21, count_area21, '21', (952, 370)),
                                         (area22, count_area22, '22', (825, 349))]:
        color = (0, 255, 0) if count == 0 else (0, 0, 255)  # Green for empty, Red for filled
        cv2.polylines(frame, [np.array(area, np.int32)], True, color, 2)
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_COMPLEX, 0.5, color, 1)

    cv2.imshow("RGB", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Exit on ESC key
        break

cap.release()
cv2.destroyAllWindows()
