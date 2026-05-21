import cv2

# 1. Carrega os modelos pré-treinados
modelo_frente = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
modelo_perfil = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_profileface.xml')

# Inicia a câmera
cap = cv2.VideoCapture(0)
print("Câmera iniciada! Pressione a tecla 'q' para sair.")

while True:
    sucesso, frame = cap.read()
    if not sucesso:
        break

    # Descobre a largura total da tela para usar na nossa matemática depois
    largura_tela = frame.shape[1]

    # 2. Converte para tons de cinza e cria a versão espelhada 🪞
    imagem_cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    imagem_cinza_espelhada = cv2.flip(imagem_cinza, 1)

    # 3. Pede para os modelos procurarem os rostos
    # Rostos de frente e de perfil (olhando para a direita) na imagem normal
    rostos_frente = modelo_frente.detectMultiScale(
        imagem_cinza, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    rostos_perfil_direito = modelo_perfil.detectMultiScale(
        imagem_cinza, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Rostos de perfil (olhando para a esquerda) na imagem espelhada
    rostos_perfil_esquerdo = modelo_perfil.detectMultiScale(
        imagem_cinza_espelhada, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # 4. Desenhando os retângulos
    # Rosto de Frente (Retângulo Verde)
    for (x, y, w, h) in rostos_frente:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

    # Rosto de Perfil Direito (Retângulo Azul)
    for (x, y, w, h) in rostos_perfil_direito:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)

    # Rosto de Perfil Esquerdo (Retângulo Amarelo usando a nossa matemática!)
    for (x_invertido, y, w, h) in rostos_perfil_esquerdo:
        x_real = largura_tela - x_invertido - w
        cv2.rectangle(frame, (x_real, y),
                      (x_real + w, y + h), (0, 255, 255), 3)

    # 5. Mostra o resultado final
    cv2.imshow("Reconhecimento Facial Completo", frame)

    # 6. Condição de parada
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
