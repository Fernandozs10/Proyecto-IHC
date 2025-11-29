using UnityEngine;
using UnityEngine.SceneManagement; // si luego quieres cargar otra escena

public class Meta : MonoBehaviour
{
    private void OnTriggerEnter(Collider other)
    {
        // Verifica si el objeto que entró es el jugador
        if (other.CompareTag("Player"))
        {
            // Muestra mensaje
            Debug.Log("¡Terminaste!");

            // O muestra un UI en pantalla
            // (aquí podrías activar un panel de UI o texto)
            
            // Si quieres detener el juego:
            Time.timeScale = 0f;

            // O si quieres cargar otra escena:
            // SceneManager.LoadScene("PantallaFinal");
        }
    }
}
