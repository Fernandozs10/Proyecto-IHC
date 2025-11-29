import mediapipe as mp
import cv2
import socket

# Inicializar MediaPipe Hands y Pose
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
hands = mp_hands.Hands(min_detection_confidence=0.7)
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

# Estado del reconocimiento
HAND_RECOGNITION = 0
BODY_RECOGNITION = 1
current_state = HAND_RECOGNITION

# Mapeo de gestos corporales a valores
body_gestures = {
    "UP": 1,
    "DOWN": 2,
    "LEFT": 3,
    "RIGHT": 4
}

def detect_thumbs_up(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    thumb_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP]
    
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    
    thumbs_up = (thumb_tip.y < thumb_ip.y < thumb_mcp.y and
                 index_tip.y > thumb_tip.y and
                 middle_tip.y > thumb_tip.y and
                 ring_tip.y > thumb_tip.y and
                 pinky_tip.y > thumb_tip.y)
    return thumbs_up

def detect_two_fingers_up(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP]
    
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    
    # Índice y medio levantados
    two_fingers_up = (
        index_tip.y < index_mcp.y and  # Dedo índice levantado
        middle_tip.y < middle_mcp.y and  # Dedo medio levantado
        ring_tip.y > middle_tip.y and  # Dedo anular cerrado
        pinky_tip.y > middle_tip.y and  # Meñique cerrado
        thumb_tip.x > thumb_mcp.x  # Pulgar cerrado
    )
    return two_fingers_up

def detect_body_gesture(landmarks):
    left_wrist = landmarks[15]
    right_wrist = landmarks[16]
    mouth_left = landmarks[9]
    mouth_right = landmarks[10]
    
    left_arm_extended = left_wrist.y < mouth_left.y
    right_arm_extended = right_wrist.y < mouth_right.y
    left_arm_flexed = left_wrist.y > mouth_left.y
    right_arm_flexed = right_wrist.y > mouth_right.y

    if left_arm_extended and right_arm_extended:
        return body_gestures["UP"]
    elif left_arm_flexed and right_arm_flexed:
        return body_gestures["DOWN"]
    elif left_arm_flexed and right_arm_extended:
        return body_gestures["LEFT"]
    elif right_arm_flexed and left_arm_extended:
        return body_gestures["RIGHT"]
    else:
        return None

# Configuración del servidor
HOST = '0.0.0.0'
PORT = 9092

server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind((HOST, PORT))
server_socket.listen(5)
print(f"Servidor escuchando en {HOST}:{PORT}")

cap = cv2.VideoCapture(0)
connection = None

try:
    while True:
        if not connection:
            print("Esperando conexion del cliente...")
            connection, address = server_socket.accept()
            print(f"Conexion establecida con {address}")
        
        ret, frame = cap.read()
        if not ret:
            print("Error al leer la camara.")
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if current_state == HAND_RECOGNITION:
            results = hands.process(image)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    if detect_thumbs_up(hand_landmarks):
                        print("¡Like detectado! Cambiando a reconocimiento corporal")
                        current_state = BODY_RECOGNITION
                        try:
                            connection.sendall(b"5\n")
                        except (BrokenPipeError, ConnectionResetError):
                            connection = None
        
        elif current_state == BODY_RECOGNITION:
            # Procesamiento de gestos corporales
            results = pose.process(image)
            if results.pose_landmarks:
                gesture = detect_body_gesture(results.pose_landmarks.landmark)
                if gesture:
                    print(f"Gesto corporal detectado: {gesture}")
                    try:
                        connection.sendall(f"{gesture}\n".encode())
                    except (BrokenPipeError, ConnectionResetError):
                        connection = None
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
            # Procesar gestos de mano para dos dedos levantados
            hand_results = hands.process(image)
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    if detect_two_fingers_up(hand_landmarks):
                        print("¡Dos dedos levantados detectados durante el vuelo! Reiniciando el juego.")
                        current_state = HAND_RECOGNITION
                        try:
                            connection.sendall(b"6\n")
                        except (BrokenPipeError, ConnectionResetError):
                            connection = None
                        break

        cv2.putText(frame, 
                    f"Modo: {'Manos' if current_state == HAND_RECOGNITION else 'Cuerpo'}", 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 255, 0), 
                    2)
        
        cv2.imshow('Detector de Gestos', frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Servidor detenido manualmente.")
finally:
    cap.release()
    cv2.destroyAllWindows()
    if connection:
        connection.close()
    server_socket.close()
    hands.close()
    pose.close()
