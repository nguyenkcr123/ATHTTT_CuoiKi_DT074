import java.security.MessageDigest;

public class HashExample {
    public byte[] checksum(byte[] content) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        return digest.digest(content);
    }
}
