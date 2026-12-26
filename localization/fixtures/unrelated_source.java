class Demo {
 void doPost(Request request, Response response) throws Exception {
  String unused=request.getParameter("unused");
  String x=request.getHeader("value");
  stmt.executeQuery(x);
 }
}
