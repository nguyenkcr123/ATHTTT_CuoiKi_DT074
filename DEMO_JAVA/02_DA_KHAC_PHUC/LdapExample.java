import jakarta.servlet.http.HttpServletRequest;
import javax.naming.directory.*;

public class LdapExample {
    public void lookup(HttpServletRequest request, DirContext context) throws Exception {
        String user = request.getParameter("user");
        SearchControls controls = new SearchControls();
        context.search("ou=people", "(uid={0})", new Object[] {user}, controls);
    }
}
