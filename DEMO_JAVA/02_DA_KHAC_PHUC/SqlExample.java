import jakarta.servlet.http.HttpServletRequest;
import java.sql.*;

public class SqlExample {
    public void search(HttpServletRequest request, Connection connection) throws Exception {
        String user = request.getParameter("user");
        try (PreparedStatement statement = connection.prepareStatement("SELECT id FROM users WHERE name = ?")) {
            statement.setString(1, user);
            statement.executeQuery();
        }
    }
}
